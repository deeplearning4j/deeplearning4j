/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx;

import lombok.extern.slf4j.Slf4j;
import onnx.Onnx;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.onnx.OnnxTensorUtils;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.compareOutputs;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.floatAttr;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.makeValueInfo;
import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.stringAttr;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Targeted regression and parity verification for the 2026-12-30/31 Apache TVM Watch wave:
 * 1. Signed-magnitude int32 bit-key comparisons for FP16/BF16 top_k & sort (TVM PR #21362).
 * 2. Broadcast-recompute penalty & cycle-safe parallel MatMul fusion (TVM PRs #21338, #21313).
 * 3. ONNX Resize explicit fractional scales & pytorch_half_pixel (TVM PR #19698 / #19570).
 * 4. ONNX InstanceNormalization FP16 large-spatial FP32 widening (TVM PR #21384).
 * 5. Transitive in-place chain & reshape/view alias lifetime preservation (TVM PR #21295).
 */
@Slf4j
@NativeTag
@Tag(TagNames.ONNX)
public class TvmCompilerWave20261231Test {

    @TempDir
    Path tempDir;

    @Test
    public void testFp16Bf16TopKAndSortSignedMagnitudeParity() {
        float[] edgeVals = new float[]{
                0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 3.25f, -3.25f,
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                Float.NaN, 2.0f, -2.0f, 1.0f, 0.0f, -64.0f
        };

        for (DataType dt : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            INDArray edge = Nd4j.createFromArray(edgeVals).castTo(dt);
            INDArray edgeF32 = edge.castTo(DataType.FLOAT);

            // Ascending and descending sort parity (Nd4j.sort 3rd arg is ascending, not descending)
            for (boolean ascending : new boolean[]{true, false}) {
                INDArray sorted = Nd4j.sort(edge.dup(), 0, ascending);
                INDArray ref = Nd4j.sort(edgeF32.dup(), 0, ascending);
                float[] got = sorted.castTo(DataType.FLOAT).toFloatVector();
                float[] exp = ref.toFloatVector();
                assertEquals(exp.length, got.length);
                int gotNans = 0;
                int expNans = 0;
                for (int i = 0; i < exp.length; i++) {
                    if (Float.isNaN(got[i])) gotNans++;
                    if (Float.isNaN(exp[i])) expNans++;
                }
                assertEquals(expNans, gotNans, "NaN count mismatch for " + dt + " ascending=" + ascending);
                // Non-NaN ordering must be strictly monotonic
                float prev = ascending ? Float.NEGATIVE_INFINITY : Float.POSITIVE_INFINITY;
                for (float v : got) {
                    if (Float.isNaN(v)) continue;
                    if (ascending) {
                        assertTrue(v >= prev, "Ascending order violated for " + dt + ": " + Arrays.toString(got));
                    } else {
                        assertTrue(v <= prev, "Descending order violated for " + dt + ": " + Arrays.toString(got));
                    }
                    prev = v;
                }
            }

            // top_k parity on [16, 4096] (TVM PR #21362 benchmark shape)
            Nd4j.getRandom().setSeed(12345L);
            INDArray mat = Nd4j.randn(DataType.FLOAT, 16, 4096).castTo(dt);
            INDArray matF32 = mat.castTo(DataType.FLOAT);

            for (int k : new int[]{1, 8, 64}) {
                INDArray[] gotOut = Nd4j.exec(DynamicCustomOp.builder("top_k")
                        .addInputs(mat)
                        .addIntegerArguments(k, 1)
                        .build());
                INDArray[] refOut = Nd4j.exec(DynamicCustomOp.builder("top_k")
                        .addInputs(matF32)
                        .addIntegerArguments(k, 1)
                        .build());
                assertArrayEquals(new long[]{16, k}, gotOut[0].shape());
                INDArray gotVals = gotOut[0].castTo(DataType.FLOAT);
                double maxDiff = gotVals.sub(refOut[0]).amaxNumber().doubleValue();
                assertEquals(0.0, maxDiff, 0.0, "top_k values mismatch for " + dt + " k=" + k);
            }

            // Quick timing readout for 16x4096 top_k(k=32)
            for (int w = 0; w < 3; w++) {
                Nd4j.exec(DynamicCustomOp.builder("top_k").addInputs(mat).addIntegerArguments(32, 1).build());
            }
            long t0 = System.nanoTime();
            int iters = 20;
            for (int i = 0; i < iters; i++) {
                Nd4j.exec(DynamicCustomOp.builder("top_k").addInputs(mat).addIntegerArguments(32, 1).build());
            }
            double avgMs = (System.nanoTime() - t0) / 1e6 / iters;
            log.info("TVM #21362 {} top_k(16x4096, k=32) avg = {} ms", dt, String.format("%.3f", avgMs));
        }
    }

    @Test
    public void testOnnxResizeFractionalScalesMatchesOrt() throws Exception {
        // TVM issue #19570 / PR #19698 exact reproducer: [1, 1, 3, 3] with scales = [1, 1, 2.5, 2.5] -> [1, 1, 7, 7]
        INDArray input = Nd4j.linspace(DataType.FLOAT, 1.0, 9.0, 9).reshape(1, 1, 3, 3);
        INDArray scales = Nd4j.createFromArray(1.0f, 1.0f, 2.5f, 2.5f);

        String[][] cases = new String[][]{
                {"nearest", "half_pixel", "round_prefer_floor"},
                {"nearest", "asymmetric", "floor"},
                {"nearest", "pytorch_half_pixel", "round_prefer_floor"},
                {"linear", "half_pixel", "round_prefer_floor"},
                {"linear", "asymmetric", "round_prefer_floor"},
                {"linear", "pytorch_half_pixel", "round_prefer_floor"},
                {"cubic", "half_pixel", "round_prefer_floor"},
                {"cubic", "pytorch_half_pixel", "round_prefer_floor"}
        };

        int idx = 0;
        for (String[] c : cases) {
            String mode = c[0];
            String coordMode = c[1];
            String nearestMode = c[2];
            Onnx.ModelProto model = buildResizeModel(
                    input.shape(), new long[]{1, 1, 7, 7}, scales, null, mode, coordMode, nearestMode);
            Path caseDir = tempDir.resolve("resize_frac_" + (idx++));
            Files.createDirectories(caseDir);
            // Bicubic uses TensorFlow's 1024-entry quantized weight LUT (kTableSize=1024, delta step ~1e-3).
            double tol = "cubic".equals(mode) ? 5e-3 : 1e-4;
            assertResizeMatchesOrt(model, caseDir, input, mode + "/" + coordMode, tol, tol);
        }
    }

    @Test
    public void testOnnxResizePytorchHalfPixelSingleOutput() throws Exception {
        // pytorch_half_pixel requires length_resized == 1 -> x_orig = 0 (pixel 0, not inSize/2 - 0.5)
        INDArray input = Nd4j.linspace(DataType.FLOAT, 1.0, 32.0, 32).reshape(1, 2, 4, 4);
        INDArray sizes1x1 = Nd4j.createFromArray(1L, 2L, 1L, 1L);
        INDArray sizes1x6 = Nd4j.createFromArray(1L, 2L, 1L, 6L);

        int idx = 0;
        for (String mode : new String[]{"nearest", "linear", "cubic"}) {
            double tol = "cubic".equals(mode) ? 5e-3 : 1e-4;
            Onnx.ModelProto m1 = buildResizeModel(
                    input.shape(), new long[]{1, 2, 1, 1}, null, sizes1x1, mode, "pytorch_half_pixel", "round_prefer_floor");
            Path dir1 = tempDir.resolve("resize_php_1x1_" + (idx++));
            Files.createDirectories(dir1);
            assertResizeMatchesOrt(m1, dir1, input, "1x1/" + mode, tol, tol);

            Onnx.ModelProto m2 = buildResizeModel(
                    input.shape(), new long[]{1, 2, 1, 6}, null, sizes1x6, mode, "pytorch_half_pixel", "round_prefer_floor");
            Path dir2 = tempDir.resolve("resize_php_1x6_" + (idx++));
            Files.createDirectories(dir2);
            assertResizeMatchesOrt(m2, dir2, input, "1x6/" + mode, tol, tol);
        }
    }

    @Test
    public void testOnnxInstanceNormFp16LargeSpatialNoOverflow() throws Exception {
        // TVM PR #21384: 256x256 spatial size = 65536 > 65504 (FP16 max) overflows FP16 divisor if not widened
        Nd4j.getRandom().setSeed(777L);
        INDArray xFp32 = Nd4j.randn(DataType.FLOAT, 1, 2, 256, 256).muli(2.0f).addi(1.5f);
        INDArray xFp16 = xFp32.castTo(DataType.HALF);
        INDArray scaleFp16 = Nd4j.createFromArray(1.25f, 0.75f).castTo(DataType.HALF);
        INDArray biasFp16 = Nd4j.createFromArray(-0.5f, 0.25f).castTo(DataType.HALF);

        Onnx.GraphProto.Builder graph = Onnx.GraphProto.newBuilder().setName("instnorm_fp16");
        graph.addInput(makeValueInfo("X", DataType.HALF, new long[]{1, 2, 256, 256}));
        graph.addInitializer(OnnxTensorUtils.toTensorProto(scaleFp16, "scale"));
        graph.addInitializer(OnnxTensorUtils.toTensorProto(biasFp16, "B"));
        graph.addOutput(makeValueInfo("Y", DataType.HALF, new long[]{1, 2, 256, 256}));
        graph.addNode(Onnx.NodeProto.newBuilder()
                .setOpType("InstanceNormalization")
                .setName("in_0")
                .addInput("X").addInput("scale").addInput("B")
                .addOutput("Y")
                .addAttribute(floatAttr("epsilon", 1e-5f))
                .build());

        Onnx.ModelProto model = Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph.build())
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(13).build())
                .build();

        Path dir = tempDir.resolve("instnorm_fp16");
        Files.createDirectories(dir);
        File modelFile = dir.resolve("model.onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());

        Nd4j.getExecutioner().commit();
        Map<String, INDArray> inputs = Collections.singletonMap("X", xFp16);

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        SameDiff sd = importer.runImport(modelFile.getAbsolutePath(), inputs, false, false);
        Map<String, INDArray> sdOut = sd.outputAll(inputs);
        INDArray actual = sdOut.get("Y");
        assertNotNull(actual, "Missing InstanceNormalization output Y");
        assertEquals(DataType.HALF, actual.dataType(), "Output must preserve HALF dtype");
        assertArrayEquals(new long[]{1, 2, 256, 256}, actual.shape());

        INDArray actualFp32 = actual.castTo(DataType.FLOAT);
        assertFalse(actualFp32.isNaN().any(), "FP16 256x256 InstanceNormalization produced NaN");
        assertFalse(actualFp32.isInfinite().any(), "FP16 256x256 InstanceNormalization produced Inf");

        // Exact FP32 ground truth on the quantized FP16 input
        INDArray xIn = xFp16.castTo(DataType.FLOAT).reshape(1, 2, 256 * 256);
        INDArray mean = xIn.mean(true, 2);
        INDArray var = xIn.var(false, 2).reshape(1, 2, 1);
        INDArray norm = xIn.sub(mean).div(Nd4j.math.sqrt(var.add(1e-5f)));
        INDArray ref = norm.mul(scaleFp16.castTo(DataType.FLOAT).reshape(1, 2, 1))
                .add(biasFp16.castTo(DataType.FLOAT).reshape(1, 2, 1))
                .reshape(1, 2, 256, 256);

        double maxErr = Nd4j.math.abs(actualFp32.sub(ref)).amaxNumber().doubleValue();
        log.info("TVM #21384 FP16 256x256 InstanceNormalization maxAbsErr vs FP32 ref = {}", maxErr);
        assertTrue(maxErr < 2e-2, "FP16 256x256 InstanceNormalization error too high: " + maxErr);
    }

    @Test
    public void testReshapeInPlaceChainAliasLifetimeSafety() {
        // TVM PR #21295 / #21378: in-place chain feeding a reshape view that stays live past later ops
        Nd4j.getRandom().setSeed(42L);
        INDArray xVal = Nd4j.randn(DataType.FLOAT, 4, 16);
        INDArray wVal = Nd4j.randn(DataType.FLOAT, 16, 16);
        INDArray bVal = Nd4j.randn(DataType.FLOAT, 1, 16);
        INDArray extraVal = Nd4j.randn(DataType.FLOAT, 4, 4, 4);

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 16);
        SDVariable w = sd.var("w", wVal);
        SDVariable b = sd.var("b", bVal);
        SDVariable extra = sd.var("extra", extraVal);

        SDVariable h0 = sd.linalg.mmul(x, w);
        SDVariable h1 = h0.add(b);
        SDVariable h2 = sd.nn.relu(h1, 0.0);
        SDVariable h3 = sd.math.tanh(h2);
        SDVariable view3d = h3.reshape(4, 4, 4);
        // Intervening work to trigger buffer release/coloring if lifetimes weren't propagated transitively
        SDVariable noise = sd.nn.sigmoid(x.add(1.0f)).mul(0.5f).reshape(4, 4, 4);
        SDVariable out = view3d.add(extra).add(noise).rename("out");

        INDArray refH3 = Nd4j.math.tanh(Nd4j.nn.relu(xVal.mmul(wVal).add(bVal), 0.0));
        INDArray refNoise = Nd4j.nn.sigmoid(xVal.add(1.0f)).mul(0.5f).reshape(4, 4, 4);
        INDArray expected = refH3.reshape(4, 4, 4).add(extraVal).add(refNoise);

        // Run 4 iterations to exercise DSP cold -> frozen -> replay transitions
        for (int iter = 0; iter < 4; iter++) {
            INDArray actual = sd.outputSingle(Collections.singletonMap("x", xVal), "out");
            double maxDiff = actual.sub(expected).amaxNumber().doubleValue();
            assertTrue(maxDiff < 1e-4, "Reshape/in-place alias mismatch on iter " + iter + ": " + maxDiff);
        }
    }

    @Test
    public void testParallelMatmulAndBroadcastFusionParity() {
        // TVM PR #21313 (horizontal Q/K/V + SwiGLU parallel MatMul) + PR #21338 (expensive-producer broadcast)
        Nd4j.getRandom().setSeed(99L);
        INDArray xVal = Nd4j.randn(DataType.FLOAT, 8, 32);
        INDArray wqVal = Nd4j.randn(DataType.FLOAT, 32, 32);
        INDArray wkVal = Nd4j.randn(DataType.FLOAT, 32, 32);
        INDArray wvVal = Nd4j.randn(DataType.FLOAT, 32, 32);
        INDArray vecVal = Nd4j.randn(DataType.FLOAT, 1, 32);

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 8, 32);
        SDVariable wq = sd.var("wq", wqVal);
        SDVariable wk = sd.var("wk", wkVal);
        SDVariable wv = sd.var("wv", wvVal);
        SDVariable vec = sd.var("vec", vecVal);

        SDVariable q = sd.linalg.mmul(x, wq);
        SDVariable k = sd.linalg.mmul(x, wk);
        SDVariable v = sd.linalg.mmul(x, wv);
        // Expensive transcendental producer broadcast across rows (PR #21338)
        SDVariable expVec = sd.math.exp(vec.mul(0.25f));
        SDVariable out = q.add(k).add(v).add(expVec).rename("out");

        INDArray expected = xVal.mmul(wqVal).add(xVal.mmul(wkVal)).add(xVal.mmul(wvVal))
                .add(Nd4j.math.exp(vecVal.mul(0.25f)));

        for (int iter = 0; iter < 4; iter++) {
            INDArray actual = sd.outputSingle(Collections.singletonMap("x", xVal), "out");
            double maxDiff = actual.sub(expected).amaxNumber().doubleValue();
            assertTrue(maxDiff < 1e-3, "Parallel MatMul + broadcast mismatch on iter " + iter + ": " + maxDiff);
        }
    }

    @Test
    public void testWideHeadDim512FusedDecodeAttentionParity() {
        // TVM PR #21002 / Gemma-4 / MLA wide-head decode: D=512, DV=512, GQA Hq=4, Hkv=2, Sq=1, cacheLen=64
        final int batch = 1;
        final int numHeadsQ = 4;
        final int numHeadsKV = 2;
        final int headDim = 512;
        final int cacheMaxSeqLen = 64;
        final int activePos = 31;
        final double scale = 1.0 / Math.sqrt(headDim);

        Nd4j.getRandom().setSeed(20261231L);
        INDArray qF32 = Nd4j.randn(DataType.FLOAT, batch, 1, numHeadsQ, headDim).muli(0.25f);
        INDArray kStepF32 = Nd4j.randn(DataType.FLOAT, batch, 1, numHeadsKV, headDim).muli(0.25f);
        INDArray vStepF32 = Nd4j.randn(DataType.FLOAT, batch, 1, numHeadsKV, headDim).muli(0.25f);
        INDArray kCacheInit = Nd4j.randn(DataType.FLOAT, batch, cacheMaxSeqLen, numHeadsKV, headDim).muli(0.25f);
        INDArray vCacheInit = Nd4j.randn(DataType.FLOAT, batch, cacheMaxSeqLen, numHeadsKV, headDim).muli(0.25f);

        // Compute exact pure-Java reference over [0..activePos] with kStep/vStep written at activePos
        float[] qArr = qF32.toFloatVector();
        float[] kStepArr = kStepF32.toFloatVector();
        float[] vStepArr = vStepF32.toFloatVector();
        float[] kCacheArr = kCacheInit.toFloatVector();
        float[] vCacheArr = vCacheInit.toFloatVector();
        for (int hk = 0; hk < numHeadsKV; hk++) {
            int dstOff = (activePos * numHeadsKV + hk) * headDim;
            int srcOff = hk * headDim;
            System.arraycopy(kStepArr, srcOff, kCacheArr, dstOff, headDim);
            System.arraycopy(vStepArr, srcOff, vCacheArr, dstOff, headDim);
        }
        float[] refOut = new float[numHeadsQ * headDim];
        int groupSize = numHeadsQ / numHeadsKV;
        int validLen = activePos + 1;
        for (int hq = 0; hq < numHeadsQ; hq++) {
            int hk = hq / groupSize;
            double[] scores = new double[validLen];
            double maxScore = Double.NEGATIVE_INFINITY;
            for (int t = 0; t < validLen; t++) {
                double dot = 0.0;
                int qOff = hq * headDim;
                int kOff = (t * numHeadsKV + hk) * headDim;
                for (int d = 0; d < headDim; d++) {
                    dot += (double) qArr[qOff + d] * (double) kCacheArr[kOff + d];
                }
                scores[t] = dot * scale;
                if (scores[t] > maxScore) maxScore = scores[t];
            }
            double sumExp = 0.0;
            double[] probs = new double[validLen];
            for (int t = 0; t < validLen; t++) {
                probs[t] = Math.exp(scores[t] - maxScore);
                sumExp += probs[t];
            }
            for (int d = 0; d < headDim; d++) {
                double acc = 0.0;
                for (int t = 0; t < validLen; t++) {
                    acc += (probs[t] / sumExp) * vCacheArr[(t * numHeadsKV + hk) * headDim + d];
                }
                refOut[hq * headDim + d] = (float) acc;
            }
        }

        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, batch, 1, numHeadsQ, headDim);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, batch, 1, numHeadsKV, headDim);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, batch, 1, numHeadsKV, headDim);
        SDVariable keys = sd.placeHolder("keys", DataType.FLOAT, batch, cacheMaxSeqLen, numHeadsKV, headDim);
        SDVariable values = sd.placeHolder("values", DataType.FLOAT, batch, cacheMaxSeqLen, numHeadsKV, headDim);
        SDVariable pos = sd.placeHolder("pos", DataType.INT64);
        sd.nn.dotProductAttentionV2("attn_out", q, v, k, null, null, keys, values, pos, null,
                scale, 0.0, false, false);

        INDArray kCacheWork = kCacheInit.dup();
        INDArray vCacheWork = vCacheInit.dup();
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("q", qF32);
        feed.put("k", kStepF32);
        feed.put("v", vStepF32);
        feed.put("keys", kCacheWork);
        feed.put("values", vCacheWork);
        feed.put("pos", Nd4j.scalar(DataType.INT64, activePos));

        // Execute 3 times to cover cold + frozen + replay on Vulkan/CPU/CUDA
        for (int iter = 0; iter < 3; iter++) {
            INDArray out = sd.outputSingle(feed, "attn_out");
            assertArrayEquals(new long[]{batch, 1, numHeadsQ, headDim}, out.shape());
            float[] actual = out.toFloatVector();
            double maxErr = 0.0;
            for (int i = 0; i < refOut.length; i++) {
                double diff = Math.abs(refOut[i] - actual[i]);
                if (diff > maxErr) maxErr = diff;
            }
            log.info("TVM #21002 D=512, DV=512 decode attention iter={} maxAbsErr={}", iter, maxErr);
            assertTrue(maxErr < 1e-3, "D=512/DV=512 decode attention mismatch on iter " + iter + ": " + maxErr);
        }
    }

    private static Onnx.ModelProto buildResizeModel(long[] inShape, long[] outShape,
                                                    INDArray scales, INDArray sizes,
                                                    String mode, String coordMode, String nearestMode) {
        Onnx.GraphProto.Builder graph = Onnx.GraphProto.newBuilder().setName("test_resize");
        graph.addInput(makeValueInfo("X", DataType.FLOAT, inShape));

        Onnx.NodeProto.Builder node = Onnx.NodeProto.newBuilder()
                .setOpType("Resize")
                .setName("resize_0")
                .addInput("X")
                .addInput(""); // empty roi

        if (scales != null) {
            graph.addInitializer(OnnxTensorUtils.toTensorProto(scales, "scales"));
            node.addInput("scales");
        } else {
            node.addInput("");
            graph.addInitializer(OnnxTensorUtils.toTensorProto(sizes, "sizes"));
            node.addInput("sizes");
        }

        node.addOutput("Y")
                .addAttribute(stringAttr("mode", mode))
                .addAttribute(stringAttr("coordinate_transformation_mode", coordMode))
                .addAttribute(stringAttr("nearest_mode", nearestMode));
        if ("cubic".equals(mode)) {
            node.addAttribute(floatAttr("cubic_coeff_a", -0.75f));
        }

        graph.addNode(node.build());
        graph.addOutput(makeValueInfo("Y", DataType.FLOAT, outShape));

        return Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph.build())
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(13).build())
                .build();
    }

    private static void assertResizeMatchesOrt(Onnx.ModelProto model, Path dir, INDArray input,
                                               String label, double maxRel, double minAbs) throws Exception {
        File modelFile = dir.resolve("model.onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        Nd4j.getExecutioner().commit();
        Map<String, INDArray> inputs = Collections.singletonMap("X", input);

        Map<String, INDArray> ortOut;
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build()) {
            ortOut = runner.exec(inputs);
        }

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        SameDiff sd = importer.runImport(modelFile.getAbsolutePath(), inputs, false, false);
        Map<String, INDArray> sdOut = sd.outputAll(inputs);

        compareOutputs(ortOut, sdOut, maxRel, minAbs);
        log.info("TVM #19698 ONNX Resize {} matched ORT within ({}, {})", label, maxRel, minAbs);
    }

    @Test
    public void testParallelMatmulGqaAndSplitConcatElisionParity() {
        Nd4j.getRandom().setSeed(20270101L);

        // Case 1: GQA Q/K/V with unequal output widths (N_Q=24, N_K=8, N_V=8) on 3D batched input [2, 4, 16]
        {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 4, 16);
            INDArray wQArr = Nd4j.randn(DataType.FLOAT, 16, 24).muli(0.25f);
            INDArray wKArr = Nd4j.randn(DataType.FLOAT, 16, 8).muli(0.25f);
            INDArray wVArr = Nd4j.randn(DataType.FLOAT, 16, 8).muli(0.25f);
            SDVariable wQ = sd.constant("wQ", wQArr);
            SDVariable wK = sd.constant("wK", wKArr);
            SDVariable wV = sd.constant("wV", wVArr);
            SDVariable q = sd.linalg.mmul("q", x, wQ);
            SDVariable k = sd.linalg.mmul("k", x, wK);
            SDVariable v = sd.linalg.mmul("v", x, wV);
            // Distinct consumers so Q, K, V are all live
            sd.math.add("outQ", q, 0.1);
            sd.math.add("outK", k, 0.2);
            sd.math.add("outV", v, 0.3);

            for (int iter = 0; iter < 6; iter++) {
                INDArray xVal = Nd4j.randn(DataType.FLOAT, 2, 4, 16).muli(0.5f);
                Map<String, INDArray> outs = sd.output(Collections.singletonMap("x", xVal), "outQ", "outK", "outV");
                INDArray x2d = xVal.reshape(8, 16);
                INDArray refQ = x2d.mmul(wQArr).reshape(2, 4, 24).addi(0.1f);
                INDArray refK = x2d.mmul(wKArr).reshape(2, 4, 8).addi(0.2f);
                INDArray refV = x2d.mmul(wVArr).reshape(2, 4, 8).addi(0.3f);
                assertTrue(outs.get("outQ").equalsWithEps(refQ, 1e-4), "GQA Q mismatch on iter " + iter);
                assertTrue(outs.get("outK").equalsWithEps(refK, 1e-4), "GQA K mismatch on iter " + iter);
                assertTrue(outs.get("outV").equalsWithEps(refV, 1e-4), "GQA V mismatch on iter " + iter);
            }
        }

        // Case 2: TVM PR #21408 — trailing concat reassembling all parallel matmul outputs (split+concat elision)
        {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 16);
            INDArray w0 = Nd4j.randn(DataType.FLOAT, 16, 12).muli(0.25f);
            INDArray w1 = Nd4j.randn(DataType.FLOAT, 16, 20).muli(0.25f);
            INDArray w2 = Nd4j.randn(DataType.FLOAT, 16, 8).muli(0.25f);
            SDVariable b0 = sd.linalg.mmul("b0", x, sd.constant("w0", w0));
            SDVariable b1 = sd.linalg.mmul("b1", x, sd.constant("w1", w1));
            SDVariable b2 = sd.linalg.mmul("b2", x, sd.constant("w2", w2));
            // Deliberately permute concat order (b2, b0, b1) to verify column-order reordering
            sd.concat("qkv_merged", -1, b2, b0, b1);

            for (int iter = 0; iter < 6; iter++) {
                INDArray xVal = Nd4j.randn(DataType.FLOAT, 3, 16).muli(0.5f);
                INDArray actual = sd.outputSingle(Collections.singletonMap("x", xVal), "qkv_merged");
                INDArray ref = Nd4j.concat(-1, xVal.mmul(w2), xVal.mmul(w0), xVal.mmul(w1));
                assertArrayEquals(new long[]{3, 40}, actual.shape());
                assertTrue(actual.equalsWithEps(ref, 1e-4), "Elided split+concat mismatch on iter " + iter);
            }
        }

        // Case 3: TVM PR #21408 mixed consumers — concat reuses merged GEMM while side consumer keeps its projection
        {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 16);
            INDArray wGate = Nd4j.randn(DataType.FLOAT, 16, 10).muli(0.25f);
            INDArray wUp = Nd4j.randn(DataType.FLOAT, 16, 14).muli(0.25f);
            SDVariable gate = sd.linalg.mmul("gate", x, sd.constant("wGate", wGate));
            SDVariable up = sd.linalg.mmul("up", x, sd.constant("wUp", wUp));
            sd.concat("packed", -1, gate, up);
            sd.nn.sigmoid("gate_sig", gate);

            for (int iter = 0; iter < 6; iter++) {
                INDArray xVal = Nd4j.randn(DataType.FLOAT, 4, 16).muli(0.5f);
                Map<String, INDArray> outs = sd.output(Collections.singletonMap("x", xVal), "packed", "gate_sig");
                INDArray refGate = xVal.mmul(wGate);
                INDArray refUp = xVal.mmul(wUp);
                INDArray refPacked = Nd4j.concat(-1, refGate, refUp);
                INDArray refSig = Nd4j.nn.sigmoid(refGate);
                assertTrue(outs.get("packed").equalsWithEps(refPacked, 1e-4), "Mixed concat mismatch on iter " + iter);
                assertTrue(outs.get("gate_sig").equalsWithEps(refSig, 1e-4), "Mixed side consumer mismatch on iter " + iter);
            }
        }

        // Case 4: TVM PR #21407 tensor-weight guard — 1D vector RHS must NOT be misgrouped or crash
        {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 16);
            INDArray vec0 = Nd4j.randn(DataType.FLOAT, 16).muli(0.25f);
            INDArray vec1 = Nd4j.randn(DataType.FLOAT, 16).muli(0.25f);
            sd.linalg.mmul("mv0", x, sd.constant("v0", vec0));
            sd.linalg.mmul("mv1", x, sd.constant("v1", vec1));
            for (int iter = 0; iter < 4; iter++) {
                INDArray xVal = Nd4j.randn(DataType.FLOAT, 4, 16);
                Map<String, INDArray> outs = sd.output(Collections.singletonMap("x", xVal), "mv0", "mv1");
                assertTrue(outs.get("mv0").equalsWithEps(xVal.mmul(vec0), 1e-4));
                assertTrue(outs.get("mv1").equalsWithEps(xVal.mmul(vec1), 1e-4));
            }
        }
    }

    @Test
    public void testOnnxHardSigmoidAlphaBetaAndZeroSlopeNonfiniteMatchesOrt() throws Exception {
        float[] testVals = new float[]{
                -10.0f, -3.0f, -2.5f, -0.5f, 0.0f, 0.5f, 2.5f, 3.0f, 10.0f,
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN
        };
        INDArray xF32 = Nd4j.create(testVals, new long[]{3, 4}, DataType.FLOAT);
        INDArray xF16 = xF32.castTo(DataType.FLOAT16);

        // 1. Default ONNX HardSigmoid (alpha=0.2, beta=0.5)
        assertHardSigmoidMatchesOrt(0.2f, 0.5f, xF32, tempDir.resolve("hs_default"), "default_f32", 1e-5);
        // 2. MobileNetV3 / PyTorch HardSigmoid (alpha=1/6, beta=0.5) in FP32 and FP16
        assertHardSigmoidMatchesOrt(1.0f / 6.0f, 0.5f, xF32, tempDir.resolve("hs_mobilenet_f32"), "mobilenet_f32", 1e-5);
        assertHardSigmoidMatchesOrt(1.0f / 6.0f, 0.5f, xF16, tempDir.resolve("hs_mobilenet_f16"), "mobilenet_f16", 2e-3);
        // 3. Negative slope (alpha=-0.25, beta=0.75)
        assertHardSigmoidMatchesOrt(-0.25f, 0.75f, xF32, tempDir.resolve("hs_neg_slope"), "neg_slope_f32", 1e-5);
        // 4. TVM PR #21411: Zero-slope HardSigmoid MUST preserve NaN for NaN, +Inf, and -Inf
        assertHardSigmoidMatchesOrt(0.0f, 0.35f, xF32, tempDir.resolve("hs_zero_mid"), "zero_mid_f32", 1e-5);
        assertHardSigmoidMatchesOrt(0.0f, 1.5f, xF32, tempDir.resolve("hs_zero_hi"), "zero_hi_f32", 1e-5);
        assertHardSigmoidMatchesOrt(0.0f, -0.5f, xF32, tempDir.resolve("hs_zero_lo"), "zero_lo_f32", 1e-5);
        assertHardSigmoidMatchesOrt(0.0f, 0.35f, xF16, tempDir.resolve("hs_zero_f16"), "zero_mid_f16", 2e-3);

        // 5. Direct native `hardsigmoid` DynamicCustomOp with optional [alpha, beta] tArgs
        {
            INDArray outCustom = Nd4j.create(DataType.FLOAT, 3, 4);
            DynamicCustomOp opCustom = DynamicCustomOp.builder("hardsigmoid")
                    .addInputs(xF32)
                    .addOutputs(outCustom)
                    .addFloatingPointArguments(1.0 / 6.0, 0.5)
                    .build();
            Nd4j.getExecutioner().exec(opCustom);
            float[] vals = outCustom.toFloatVector();
            for (int i = 0; i < testVals.length; i++) {
                float expected = Math.max(0.0f, Math.min(1.0f, (1.0f / 6.0f) * testVals[i] + 0.5f));
                if (Float.isNaN(expected)) {
                    assertTrue(Float.isNaN(vals[i]), "Native hardsigmoid custom alpha should preserve NaN at " + i);
                } else {
                    assertEquals(expected, vals[i], 1e-5f, "Native hardsigmoid custom alpha mismatch at " + i);
                }
            }
        }
        {
            INDArray outZero = Nd4j.create(DataType.FLOAT, 3, 4);
            DynamicCustomOp opZero = DynamicCustomOp.builder("hardsigmoid")
                    .addInputs(xF32)
                    .addOutputs(outZero)
                    .addFloatingPointArguments(0.0, 0.35)
                    .build();
            Nd4j.getExecutioner().exec(opZero);
            float[] vals = outZero.toFloatVector();
            for (int i = 0; i < testVals.length; i++) {
                if (Float.isFinite(testVals[i])) {
                    assertEquals(0.35f, vals[i], 1e-5f, "Native hardsigmoid alpha=0 finite mismatch at " + i);
                } else {
                    assertTrue(Float.isNaN(vals[i]),
                            "Native hardsigmoid alpha=0 must return NaN for nonfinite " + testVals[i] + ", got " + vals[i]);
                }
            }
        }
    }

    private static void assertHardSigmoidMatchesOrt(float alpha, float beta, INDArray input,
                                                    Path dir, String label, double tol) throws Exception {
        Files.createDirectories(dir);
        Onnx.GraphProto.Builder graph = Onnx.GraphProto.newBuilder().setName("test_hardsigmoid_" + label);
        graph.addInput(makeValueInfo("X", input.dataType(), input.shape()));
        Onnx.NodeProto node = Onnx.NodeProto.newBuilder()
                .setOpType("HardSigmoid")
                .setName("hs_0")
                .addInput("X")
                .addOutput("Y")
                .addAttribute(floatAttr("alpha", alpha))
                .addAttribute(floatAttr("beta", beta))
                .build();
        graph.addNode(node);
        graph.addOutput(makeValueInfo("Y", input.dataType(), input.shape()));
        Onnx.ModelProto model = Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph.build())
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(13).build())
                .build();

        File modelFile = dir.resolve("model.onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        Nd4j.getExecutioner().commit();

        Map<String, INDArray> inputs = Collections.singletonMap("X", input);
        Map<String, INDArray> ortOut;
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build()) {
            ortOut = runner.exec(inputs);
        }

        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        SameDiff sd = importer.runImport(modelFile.getAbsolutePath(), inputs, false, false);
        Map<String, INDArray> sdOut = sd.outputAll(inputs);

        INDArray expected = ortOut.get("Y").castTo(DataType.FLOAT);
        INDArray actual = sdOut.get("Y").castTo(DataType.FLOAT);
        assertEquals(input.dataType(), sdOut.get("Y").dataType(), "Dtype mismatch for " + label);
        float[] expArr = expected.toFloatVector();
        float[] actArr = actual.toFloatVector();
        assertEquals(expArr.length, actArr.length);
        for (int i = 0; i < expArr.length; i++) {
            if (Float.isNaN(expArr[i])) {
                assertTrue(Float.isNaN(actArr[i]),
                        "TVM #21411 HardSigmoid " + label + " expected NaN at idx=" + i + " but got " + actArr[i]);
            } else {
                assertEquals(expArr[i], actArr[i], (float) tol,
                        "TVM #21411 HardSigmoid " + label + " mismatch at idx=" + i);
            }
        }
        log.info("TVM #21411 ONNX HardSigmoid {} (alpha={}, beta={}) matched ORT exactly (including nonfinite)",
                label, alpha, beta);
    }
}
