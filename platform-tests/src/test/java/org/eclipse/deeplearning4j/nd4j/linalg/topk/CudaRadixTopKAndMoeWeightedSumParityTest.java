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

package org.eclipse.deeplearning4j.nd4j.linalg.topk;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeWeightedSum;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies:
 * <ol>
 *   <li>CUDA 3-pass (11+11+10-bit) fused single-block SMEM radix select {@code top_k}
 *       (llama.cpp PR #36394) across {@code FLOAT}, {@code BFLOAT16}, and {@code HALF},
 *       covering SMEM-cached rows ({@code <= 4096}), uncached aligned 128-bit rows
 *       ({@code 12288}, {@code 152064}), exact tie-breaking, {@code -0.0 == +0.0},
 *       {@code NaN} / {@code +Inf} ordering, exact-bin early exit, and throughput.</li>
 *   <li>CUDA 128-bit hardware-intrinsic {@code bfloat162}/{@code half2} vectorized
 *       {@code moe_weighted_sum} (llama.cpp PR #36363) parity and throughput.</li>
 * </ol>
 */
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class CudaRadixTopKAndMoeWeightedSumParityTest {

    private static INDArray[] execTopK(INDArray x, int k, boolean sorted) {
        DynamicCustomOp op = DynamicCustomOp.builder("top_k")
                .addInputs(x)
                .addIntegerArguments(k)
                .addBooleanArguments(sorted)
                .build();
        return Nd4j.exec(op);
    }

    private static long encodeKey(float v) {
        if (Float.isNaN(v)) return 0xFFFFFFFFL;
        float c = (v == 0.0f) ? 0.0f : v;
        int u = Float.floatToRawIntBits(c);
        int ordered = ((u & 0x80000000) != 0) ? ~u : (u | 0x80000000);
        return Integer.toUnsignedLong(ordered);
    }

    private static int[] referenceUnsortedTopKIndices(float[] row, int k) {
        int n = row.length;
        Integer[] order = new Integer[n];
        long[] keys = new long[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
            keys[i] = encodeKey(row[i]);
        }
        Arrays.sort(order, (a, b) -> {
            int cmp = Long.compare(keys[b], keys[a]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });
        int[] selected = new int[k];
        for (int i = 0; i < k; i++) {
            selected[i] = order[i];
        }
        Arrays.sort(selected); // unsorted top_k emits the selected set in ascending index order
        return selected;
    }

    private static void verifyTopKCase(DataType dtype, int rows, int width, int k, boolean injectEdgeValues, long seed) {
        Random rng = new Random(seed);
        float[] flat = new float[rows * width];
        for (int i = 0; i < flat.length; i++) {
            flat[i] = (rng.nextFloat() - 0.5f) * 20.0f;
        }
        if (injectEdgeValues) {
            // Inject NaNs, +Inf, -Inf, -0.0f, +0.0f, and heavy ties to stress 3-pass radix + tie-breaking
            for (int r = 0; r < rows; r++) {
                int base = r * width;
                flat[base + 3] = Float.NaN;
                flat[base + width - 5] = Float.NaN;
                flat[base + 11] = Float.POSITIVE_INFINITY;
                flat[base + 17] = Float.NEGATIVE_INFINITY;
                flat[base + 23] = -0.0f;
                flat[base + 29] = 0.0f;
                for (int t = 100; t < Math.min(width, 140); t++) {
                    flat[base + t] = 7.5f; // heavy tie cluster around threshold
                }
            }
        }

        INDArray x = Nd4j.create(flat, new long[]{rows, width}, DataType.FLOAT).castTo(dtype);
        float[] xQuant = x.castTo(DataType.FLOAT).reshape(rows * width).toFloatVector();

        INDArray[] out = execTopK(x, k, false);
        INDArray vals = out[0];
        INDArray idxs = out[1];
        assertEquals(dtype, vals.dataType());
        assertArrayEquals(new long[]{rows, k}, vals.shape());
        assertArrayEquals(new long[]{rows, k}, idxs.shape());

        float[] actualVals = vals.castTo(DataType.FLOAT).reshape(rows * k).toFloatVector();
        int[] actualIdxs = idxs.reshape(rows * k).toIntVector();

        for (int r = 0; r < rows; r++) {
            float[] rowVals = Arrays.copyOfRange(xQuant, r * width, (r + 1) * width);
            int[] expIdx = referenceUnsortedTopKIndices(rowVals, k);
            int[] actIdx = Arrays.copyOfRange(actualIdxs, r * k, (r + 1) * k);
            assertArrayEquals(expIdx, actIdx,
                    "top_k unsorted index mismatch dtype=" + dtype + " width=" + width + " k=" + k + " row=" + r);
            for (int j = 0; j < k; j++) {
                float expV = rowVals[expIdx[j]];
                float actV = actualVals[r * k + j];
                if (Float.isNaN(expV)) {
                    assertTrue(Float.isNaN(actV), "Expected NaN at row=" + r + " j=" + j);
                } else {
                    assertEquals(expV, actV, 0.0f,
                            "top_k value mismatch dtype=" + dtype + " width=" + width + " k=" + k + " row=" + r + " j=" + j);
                }
            }
        }

        x.close();
        vals.close();
        idxs.close();
    }

    @Test
    void testThreePassFusedRadixTopKParityAndBench() {
        // 1. SMEM-cached path (width <= 4096) across FLOAT, BFLOAT16, HALF + edge values (NaN/Inf/ties)
        verifyTopKCase(DataType.FLOAT, 4, 1024, 128, true, 1001L);
        verifyTopKCase(DataType.BFLOAT16, 4, 1024, 128, true, 1002L);
        verifyTopKCase(DataType.HALF, 4, 1024, 128, true, 1003L);
        verifyTopKCase(DataType.FLOAT, 3, 3072, 512, false, 1004L);

        // 2. Uncached aligned 128-bit path (width > 4096): QSA 12288 k=512 + 152K vocab k=64
        verifyTopKCase(DataType.FLOAT, 2, 12288, 512, true, 1005L);
        verifyTopKCase(DataType.BFLOAT16, 2, 12288, 512, false, 1006L);
        verifyTopKCase(DataType.HALF, 2, 12288, 512, false, 1007L);
        verifyTopKCase(DataType.FLOAT, 2, 152064, 64, false, 1008L);
        verifyTopKCase(DataType.BFLOAT16, 2, 152064, 64, false, 1009L);

        // 3. Throughput telemetry on 152K vocab (batch=4, k=64) & 12288 indexer (batch=16, k=512)
        INDArray logits152k = Nd4j.randn(DataType.FLOAT, 4, 152064);
        for (int w = 0; w < 5; w++) {
            INDArray[] r = execTopK(logits152k, 64, false);
            r[0].close();
            r[1].close();
        }
        Nd4j.getExecutioner().commit();
        int iters = 30;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            INDArray[] r = execTopK(logits152k, 64, false);
            r[0].close();
            r[1].close();
        }
        Nd4j.getExecutioner().commit();
        double ms152k = (System.nanoTime() - t0) / 1e6 / iters;
        System.out.printf("CudaRadix3PassTopKBench (FLOAT 4x152064 k=64): %.3f ms/call%n", ms152k);
        logits152k.close();

        INDArray idx12k = Nd4j.randn(DataType.BFLOAT16, 16, 12288);
        for (int w = 0; w < 5; w++) {
            INDArray[] r = execTopK(idx12k, 512, false);
            r[0].close();
            r[1].close();
        }
        Nd4j.getExecutioner().commit();
        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            INDArray[] r = execTopK(idx12k, 512, false);
            r[0].close();
            r[1].close();
        }
        Nd4j.getExecutioner().commit();
        double ms12k = (System.nanoTime() - t1) / 1e6 / iters;
        System.out.printf("CudaRadix3PassTopKBench (BFLOAT16 16x12288 k=512): %.3f ms/call%n", ms12k);
        idx12k.close();
    }

    @Test
    void testMoeWeightedSumVec16HardwareIntrinsicsParityAndBench() {
        int[][] shapes = {
                {16, 8, 1024},  // aligned V=8 fast path
                {64, 4, 4096},  // wide hidden dim V=8 fast path
                {7, 3, 130}     // non-multiple-of-8 scalar fallback
        };
        DataType[] dtypes = {DataType.BFLOAT16, DataType.HALF, DataType.FLOAT};
        Random rng = new Random(36363L);

        for (DataType dt : dtypes) {
            for (int[] sh : shapes) {
                int t = sh[0], topK = sh[1], d = sh[2];
                float[] eoF = new float[t * topK * d];
                float[] wF = new float[t * topK];
                for (int i = 0; i < eoF.length; i++) eoF[i] = (rng.nextFloat() - 0.5f) * 2.0f;
                for (int i = 0; i < wF.length; i++) wF[i] = rng.nextFloat();

                INDArray eo = Nd4j.create(eoF, new long[]{t, topK, d}, DataType.FLOAT).castTo(dt);
                INDArray w = Nd4j.create(wF, new long[]{t, topK}, DataType.FLOAT);
                float[] eoQ = eo.castTo(DataType.FLOAT).reshape(t * topK * d).toFloatVector();

                INDArray out = Nd4j.exec(new MoeWeightedSum(eo, w))[0];
                assertEquals(dt, out.dataType());
                assertArrayEquals(new long[]{t, d}, out.shape());

                float[] act = out.castTo(DataType.FLOAT).reshape(t * d).toFloatVector();
                float maxAbs = 0.0f;
                for (int ti = 0; ti < t; ti++) {
                    for (int di = 0; di < d; di++) {
                        float acc = 0.0f;
                        for (int k = 0; k < topK; k++) {
                            acc += wF[ti * topK + k] * eoQ[(ti * topK + k) * d + di];
                        }
                        float err = Math.abs(act[ti * d + di] - acc);
                        if (err > maxAbs) maxAbs = err;
                    }
                }
                float tol = (dt == DataType.FLOAT) ? 1e-4f : (dt == DataType.HALF ? 5e-3f : 4e-2f);
                assertTrue(maxAbs <= tol, "MoeWeightedSum parity fail dt=" + dt + " shape=" + Arrays.toString(sh)
                        + " maxAbs=" + maxAbs + " tol=" + tol);

                eo.close();
                w.close();
                out.close();
            }
        }

        // Throughput benchmark: T=128, topK=8, D=4096 BFLOAT16
        INDArray eoBench = Nd4j.randn(DataType.FLOAT, 128, 8, 4096).castTo(DataType.BFLOAT16);
        INDArray wBench = Nd4j.rand(DataType.FLOAT, 128, 8);
        for (int i = 0; i < 5; i++) {
            INDArray o = Nd4j.exec(new MoeWeightedSum(eoBench, wBench))[0];
            o.close();
        }
        Nd4j.getExecutioner().commit();
        int iters = 50;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            INDArray o = Nd4j.exec(new MoeWeightedSum(eoBench, wBench))[0];
            o.close();
        }
        Nd4j.getExecutioner().commit();
        double ms = (System.nanoTime() - t0) / 1e6 / iters;
        System.out.printf("CudaMoeWeightedSumVec16Bench (BFLOAT16 128x8x4096): %.3f ms/call%n", ms);
        eoBench.close();
        wBench.close();
    }
}
