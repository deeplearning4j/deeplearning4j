/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

@Slf4j
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class TestSegmentAndSpecializedGemmCuda {

    private static INDArray execSegmentGemm(INDArray input, INDArray weights,
                                            INDArray offsets, INDArray sizes, INDArray preallocOut) {
        DynamicCustomOp.DynamicCustomOpsBuilder b = DynamicCustomOp.builder("segment_gemm")
            .addInputs(input, weights, offsets, sizes);
        if (preallocOut != null) {
            b.addOutputs(preallocOut);
            Nd4j.exec(b.build());
            return preallocOut;
        }
        return Nd4j.exec(b.build())[0];
    }

    @Test
    void testSegmentGemmDisjointExpertsAllFloatTypesAndFallback() {
        int numExperts = 4;
        int totalTokens = 30;
        int inDim = 64;
        int outDim = 48;
        // Leave tokens [12..15) and [28..30) uncovered so zero-fill is exercised alongside disjoint experts.
        long[] offArr = {0, 5, 16, 22};
        long[] szArr  = {5, 7,  6,  6};

        DataType[] types = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE};
        try (INDArray offsets = Nd4j.createFromArray(offArr);
             INDArray sizes = Nd4j.createFromArray(szArr);
             INDArray baseIn = Nd4j.rand(DataType.FLOAT, totalTokens, inDim).subi(0.5f);
             INDArray baseW = Nd4j.rand(DataType.FLOAT, numExperts, inDim, outDim).subi(0.5f)) {

            // Build exact FP64 reference per expert.
            INDArray refF64 = Nd4j.zeros(DataType.DOUBLE, totalTokens, outDim);
            try (INDArray in64 = baseIn.castTo(DataType.DOUBLE);
                 INDArray w64 = baseW.castTo(DataType.DOUBLE)) {
                for (int e = 0; e < numExperts; e++) {
                    long lo = offArr[e];
                    long hi = lo + szArr[e];
                    try (INDArray aSeg = in64.get(NDArrayIndex.interval(lo, hi), NDArrayIndex.all());
                         INDArray wExp = w64.get(NDArrayIndex.point(e), NDArrayIndex.all(), NDArrayIndex.all());
                         INDArray prod = aSeg.mmul(wExp)) {
                        refF64.get(NDArrayIndex.interval(lo, hi), NDArrayIndex.all()).assign(prod);
                    }
                }
            }
            double maxRef = Transforms.abs(refF64).maxNumber().doubleValue();

            for (DataType dt : types) {
                try (INDArray in = (dt == DataType.FLOAT) ? baseIn.dup() : baseIn.castTo(dt);
                     INDArray w = (dt == DataType.FLOAT) ? baseW.dup() : baseW.castTo(dt);
                     INDArray out = execSegmentGemm(in, w, offsets, sizes, null);
                     INDArray out64 = (dt == DataType.DOUBLE) ? out.dup() : out.castTo(DataType.DOUBLE)) {
                    Assertions.assertEquals(dt, out.dataType());
                    Assertions.assertArrayEquals(new long[]{totalTokens, outDim}, out.shape());
                    double maxAbs = Transforms.abs(out64.sub(refF64)).maxNumber().doubleValue();
                    double tol = dt == DataType.DOUBLE ? 1e-11
                        : (dt == DataType.FLOAT ? 1e-4
                        : (dt == DataType.HALF ? 2e-2 : 6e-2));
                    Assertions.assertTrue(maxAbs <= tol * Math.max(1.0, maxRef),
                        String.format("segment_gemm %s mismatch: maxAbs=%.8f maxRef=%.4f", dt, maxAbs, maxRef));
                }
            }

            // Verify BLAS-disabled path (2D shared-mem fallback kernel) matches FP32 cuBLAS path.
            boolean prevBlas = Nd4j.getEnvironment().isEnableBlas();
            Nd4j.getEnvironment().setEnableBlas(false);
            try (INDArray outFallback = execSegmentGemm(baseIn, baseW, offsets, sizes, null);
                 INDArray out64 = outFallback.castTo(DataType.DOUBLE)) {
                double maxAbs = Transforms.abs(out64.sub(refF64)).maxNumber().doubleValue();
                Assertions.assertTrue(maxAbs <= 1e-4 * Math.max(1.0, maxRef),
                    String.format("segment_gemm BLAS-off fallback mismatch: maxAbs=%.8f", maxAbs));
            } finally {
                Nd4j.getEnvironment().setEnableBlas(prevBlas);
            }
            refF64.close();
        }
    }

    @Test
    void testSegmentGemmOverlappingSegmentsPreservesFirstExpertOwnership() {
        int numExperts = 3, totalTokens = 10, inDim = 32, outDim = 24;
        // Expert 0 owns [0..6), Expert 1 overlaps [4..8) -> tokens 4,5 must stay Expert 0; 6,7 go to Expert 1.
        long[] offArr = {0, 4, 8};
        long[] szArr  = {6, 4, 2};
        try (INDArray offsets = Nd4j.createFromArray(offArr);
             INDArray sizes = Nd4j.createFromArray(szArr);
             INDArray in = Nd4j.rand(DataType.FLOAT, totalTokens, inDim).subi(0.5f);
             INDArray w = Nd4j.rand(DataType.FLOAT, numExperts, inDim, outDim).subi(0.5f);
             INDArray out = execSegmentGemm(in, w, offsets, sizes, null)) {
            int[] expectedOwner = {0, 0, 0, 0, 0, 0, 1, 1, 2, 2};
            for (int t = 0; t < totalTokens; t++) {
                try (INDArray rowIn = in.get(NDArrayIndex.interval(t, t + 1), NDArrayIndex.all());
                     INDArray wExp = w.get(NDArrayIndex.point(expectedOwner[t]), NDArrayIndex.all(), NDArrayIndex.all());
                     INDArray expected = rowIn.mmul(wExp);
                     INDArray actual = out.get(NDArrayIndex.interval(t, t + 1), NDArrayIndex.all())) {
                    float maxAbs = Transforms.abs(actual.sub(expected)).maxNumber().floatValue();
                    Assertions.assertTrue(maxAbs < 1e-4f,
                        String.format("Overlap token %d (owner %d) mismatch: maxAbs=%.6f", t, expectedOwner[t], maxAbs));
                }
            }
        }
    }

    @Test
    void testSegmentGemmMoePrefillTiming() {
        int numExperts = 8, tokensPerExpert = 256, totalTokens = numExperts * tokensPerExpert;
        int inDim = 1024, outDim = 2048;
        long[] offArr = new long[numExperts];
        long[] szArr = new long[numExperts];
        for (int e = 0; e < numExperts; e++) {
            offArr[e] = (long) e * tokensPerExpert;
            szArr[e] = tokensPerExpert;
        }
        try (INDArray offsets = Nd4j.createFromArray(offArr);
             INDArray sizes = Nd4j.createFromArray(szArr);
             INDArray in = Nd4j.rand(DataType.FLOAT, totalTokens, inDim).subi(0.5f);
             INDArray w = Nd4j.rand(DataType.FLOAT, numExperts, inDim, outDim).subi(0.5f);
             INDArray out = Nd4j.create(DataType.FLOAT, totalTokens, outDim)) {
            execSegmentGemm(in, w, offsets, sizes, out);
            Nd4j.getExecutioner().commit();

            long t0 = System.nanoTime();
            for (int it = 0; it < 5; it++) {
                execSegmentGemm(in, w, offsets, sizes, out);
            }
            Nd4j.getExecutioner().commit();
            double cuBlasMs = (System.nanoTime() - t0) / (5.0 * 1e6);

            boolean prevBlas = Nd4j.getEnvironment().isEnableBlas();
            Nd4j.getEnvironment().setEnableBlas(false);
            double fallbackMs;
            try {
                execSegmentGemm(in, w, offsets, sizes, out);
                Nd4j.getExecutioner().commit();
                long t1 = System.nanoTime();
                execSegmentGemm(in, w, offsets, sizes, out);
                Nd4j.getExecutioner().commit();
                fallbackMs = (System.nanoTime() - t1) / 1e6;
            } finally {
                Nd4j.getEnvironment().setEnableBlas(prevBlas);
            }

            log.info("segment_gemm MoE prefill [2048x1024] x [8,1024,2048]: cuBLAS={} ms, 2D-shared-mem fallback={} ms",
                String.format("%.2f", cuBlasMs), String.format("%.2f", fallbackMs));
            Assertions.assertTrue(cuBlasMs < 50.0,
                "Expected MoE prefill cuBLAS segment_gemm < 50 ms on GPU, got " + cuBlasMs + " ms");
        }
    }
}
