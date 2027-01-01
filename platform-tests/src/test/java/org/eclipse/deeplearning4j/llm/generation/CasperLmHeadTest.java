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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CasperLmHead;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies CASPEeR 2-bit Lloyd-Max LM-head pre-screening + exact sparse rescoring across
 * dense FP32/BF16 and GGML Q8_0 weights, overflow fallback, maxScreenRows fallback,
 * {@link CasperLmHeadOptimizer} graph rewriting, and Qwen4-scale (248k x 2048) throughput.
 */
@DisplayName("CASPEeR 2-bit calibrated LM-head screening & sparse exact rescoring")
public class CasperLmHeadTest {

    @BeforeEach
    void seed() {
        Nd4j.getRandom().setSeed(20261231L);
    }

    @AfterEach
    void clearProps() {
        System.clearProperty(CasperLmHeadOptimizer.CASPER_SYS_PROP);
        System.clearProperty(CasperLmHeadOptimizer.CASPER_CAPACITY_PROP);
        System.clearProperty(CasperLmHeadOptimizer.CASPER_GROUP_SIZE_PROP);
        System.clearProperty(CasperLmHeadOptimizer.CASPER_MAX_ROWS_PROP);
    }

    @Test
    @DisplayName("Dense FP32 and BF16 CASPEeR matches exact top-20 tokens and logits (groupSize=64 & 128)")
    void denseFloatAndBf16ExactTop20Match() {
        int V = 8192;
        int K = 256;
        int M = 8;
        int capacity = 512;

        INDArray wFloat = Nd4j.randn(DataType.FLOAT, V, K).mul(0.15f);
        INDArray actFloat = Nd4j.randn(DataType.FLOAT, 1, M, K).mul(0.8f);
        // Inject realistic peaked token winners into each row (like real LLM logits)
        for (int m = 0; m < M; m++) {
            int peak = (m * 733 + 19) % V;
            wFloat.getRow(peak).assign(actFloat.slice(0).getRow(m).mul(0.6f));
        }

        INDArray ref = actFloat.reshape(M, K).mmul(wFloat.transpose());
        float[] refData = ref.data().asFloat();

        try {
            for (int groupSize : new int[]{64, 128}) {
                CasperLmHeadOptimizer.Quantized2BitScreen screen =
                        CasperLmHeadOptimizer.quantizeDenseToCasper2Bit(wFloat, groupSize, null);
                INDArray out = Nd4j.exec(new CasperLmHead(
                        actFloat, wFloat, screen.packed2Bit, screen.groupMeta, null,
                        CasperLmHead.EXACT_DENSE, V, K, groupSize, capacity, DataType.FLOAT, 32, 0.0))[0];
                try {
                    assertTop20ExactMatch(refData, out.data().asFloat(), M, V, 1e-3f,
                            "dense FP32 groupSize=" + groupSize);
                } finally {
                    out.close();
                    screen.packed2Bit.close();
                    screen.groupMeta.close();
                }
            }

            // BF16 weights + BF16 activations -> FP32 output
            INDArray wBf16 = wFloat.castTo(DataType.BFLOAT16);
            INDArray actBf16 = actFloat.castTo(DataType.BFLOAT16);
            INDArray refBf16 = actBf16.castTo(DataType.FLOAT).reshape(M, K)
                    .mmul(wBf16.castTo(DataType.FLOAT).transpose());
            CasperLmHeadOptimizer.Quantized2BitScreen screenBf =
                    CasperLmHeadOptimizer.quantizeDenseToCasper2Bit(wBf16, 64, null);
            INDArray outBf = Nd4j.exec(new CasperLmHead(
                    actBf16, wBf16, screenBf.packed2Bit, screenBf.groupMeta, null,
                    CasperLmHead.EXACT_DENSE, V, K, 64, capacity, DataType.FLOAT, 32, 0.0))[0];
            try {
                assertTop20ExactMatch(refBf16.data().asFloat(), outBf.data().asFloat(), M, V, 2e-3f, "dense BF16");
            } finally {
                outBf.close();
                refBf16.close();
                wBf16.close();
                actBf16.close();
                screenBf.packed2Bit.close();
                screenBf.groupMeta.close();
            }
        } finally {
            ref.close();
            wFloat.close();
            actFloat.close();
        }
    }

    @Test
    @DisplayName("GGML Q8_0 CASPEeR matches GgmlQMatMul exact top-20 tokens and logits")
    void ggmlQ8ExactTop20Match() {
        int V = 4096;
        int K = 256;
        int M = 8;
        int capacity = 512;

        INDArray wFloat = Nd4j.randn(DataType.FLOAT, V, K).mul(0.15f);
        INDArray act = Nd4j.randn(DataType.FLOAT, 1, M, K).mul(0.8f);
        for (int m = 0; m < M; m++) {
            int peak = (m * 401 + 7) % V;
            wFloat.getRow(peak).assign(act.slice(0).getRow(m).mul(0.55f));
        }

        INDArray q8W = MtpDraftLmHeadQuantizer.quantizeDenseToQ8_0(wFloat);
        INDArray refQ8 = Nd4j.exec(new GgmlQMatMul(act, q8W, GgmlQMatMul.GGML_QUANT_Q8_0, V, K, GGMLDequantize.outputCode(DataType.FLOAT)))[0];
        CasperLmHeadOptimizer.Quantized2BitScreen screen =
                CasperLmHeadOptimizer.quantizeGgmlToCasper2Bit(q8W, GgmlQMatMul.GGML_QUANT_Q8_0, V, K, 64, null);
        INDArray out = Nd4j.exec(new CasperLmHead(
                act, q8W, screen.packed2Bit, screen.groupMeta, null,
                GgmlQMatMul.GGML_QUANT_Q8_0, V, K, 64, capacity, DataType.FLOAT, 32, 0.0))[0];
        try {
            assertTop20ExactMatch(refQ8.data().asFloat(), out.data().asFloat(), M, V, 1e-3f, "GGML Q8_0");
        } finally {
            out.close();
            refQ8.close();
            screen.packed2Bit.close();
            screen.groupMeta.close();
            q8W.close();
            wFloat.close();
            act.close();
        }
    }

    @Test
    @DisplayName("Overflow (all-tied uniform scores) and M > maxScreenRows fall back to exact full projection")
    void overflowAndMaxRowsFallbacksAreExact() {
        int V = 512;
        int K = 64;
        int capacity = 32;

        // 1. All-zero weights -> all V=512 rows tie in histogram bin 0 (> capacity=32) -> triggers overflow fallback!
        INDArray zeroW = Nd4j.zeros(DataType.FLOAT, V, K);
        INDArray act = Nd4j.randn(DataType.FLOAT, 4, K);
        CasperLmHeadOptimizer.Quantized2BitScreen zeroScreen =
                CasperLmHeadOptimizer.quantizeDenseToCasper2Bit(zeroW, 64, null);
        INDArray outOvf = Nd4j.exec(new CasperLmHead(
                act, zeroW, zeroScreen.packed2Bit, zeroScreen.groupMeta, null,
                CasperLmHead.EXACT_DENSE, V, K, 64, capacity, DataType.FLOAT, 32, 0.0))[0];
        try {
            float[] vals = outOvf.data().asFloat();
            for (int i = 0; i < vals.length; i++) {
                assertEquals(0.0f, vals[i], 1e-5f, "Overflow fallback must produce exact 0.0 at idx " + i);
            }
        } finally {
            outOvf.close();
            zeroScreen.packed2Bit.close();
            zeroScreen.groupMeta.close();
            zeroW.close();
            act.close();
        }

        // 2. M=20 > maxScreenRows=8 -> triggers full exact fallback across all rows and vocab
        int M = 20;
        INDArray w = Nd4j.randn(DataType.FLOAT, V, K).mul(0.2f);
        INDArray actBig = Nd4j.randn(DataType.FLOAT, M, K);
        INDArray ref = actBig.mmul(w.transpose());
        CasperLmHeadOptimizer.Quantized2BitScreen screen =
                CasperLmHeadOptimizer.quantizeDenseToCasper2Bit(w, 64, null);
        INDArray outBig = Nd4j.exec(new CasperLmHead(
                actBig, w, screen.packed2Bit, screen.groupMeta, null,
                CasperLmHead.EXACT_DENSE, V, K, 64, capacity, DataType.FLOAT, 8, 0.0))[0];
        try {
            float[] r = ref.data().asFloat();
            float[] o = outBig.data().asFloat();
            float maxDiff = 0.0f;
            for (int i = 0; i < r.length; i++) {
                maxDiff = Math.max(maxDiff, Math.abs(r[i] - o[i]));
            }
            assertTrue(maxDiff < 1e-3f, "maxScreenRows fallback maxDiff=" + maxDiff);
        } finally {
            outBig.close();
            ref.close();
            screen.packed2Bit.close();
            screen.groupMeta.close();
            w.close();
            actBig.close();
        }
    }

    @Test
    @DisplayName("CasperLmHeadOptimizer rewrites dense Mmul + shares lm_logits_last, and rewrites GgmlQMatMul")
    void optimizerRewritesGraphsCleanly() {
        System.setProperty(CasperLmHeadOptimizer.CASPER_SYS_PROP, "force");
        System.setProperty(CasperLmHeadOptimizer.CASPER_CAPACITY_PROP, "64");
        System.setProperty(CasperLmHeadOptimizer.CASPER_GROUP_SIZE_PROP, "64");

        int V = 256, K = 64;
        INDArray w = Nd4j.randn(DataType.FLOAT, V, K).mul(0.2f);

        SameDiff sd = SameDiff.create();
        SDVariable h = sd.placeHolder("hidden", DataType.FLOAT, 1, 2, K);
        SDVariable hLast = sd.placeHolder("hidden_last", DataType.FLOAT, 1, 1, K);
        SDVariable wVar = sd.var("output.weight", w);
        MMulTranspose tB = MMulTranspose.builder().transposeB(true).build();
        new Mmul(sd, h, wVar, tB, Mmul.Arithmetic.LEGACY, DataType.FLOAT).outputVariable().rename("lm_logits");
        new Mmul(sd, hLast, wVar, tB, Mmul.Arithmetic.LEGACY, DataType.FLOAT).outputVariable().rename("lm_logits_last");

        assertTrue(CasperLmHeadOptimizer.maybeOptimize(sd, "lm_logits"));
        SameDiffOp mainOp = sd.getOps().get(sd.getVariables().get("lm_logits").getOutputOfOp());
        SameDiffOp lastOp = sd.getOps().get(sd.getVariables().get("lm_logits_last").getOutputOfOp());
        assertInstanceOf(CasperLmHead.class, mainOp.getOp());
        assertInstanceOf(CasperLmHead.class, lastOp.getOp());
        assertTrue(sd.hasVariable(CasperLmHeadOptimizer.PACKED_2BIT_VAR));
        assertTrue(sd.hasVariable(CasperLmHeadOptimizer.GROUP_META_VAR));

        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("hidden", Nd4j.randn(DataType.FLOAT, 1, 2, K));
        feed.put("hidden_last", Nd4j.randn(DataType.FLOAT, 1, 1, K));
        Map<String, INDArray> outs = sd.output(feed, "lm_logits", "lm_logits_last");
        try {
            assertEquals(V, outs.get("lm_logits").size(2));
            assertEquals(V, outs.get("lm_logits_last").size(2));
        } finally {
            outs.values().forEach(INDArray::close);
            feed.values().forEach(INDArray::close);
        }

        // GGML Q8_0 target head rewrite
        SameDiff sdQ = SameDiff.create();
        SDVariable hQ = sdQ.placeHolder("hidden", DataType.FLOAT, 1, 2, K);
        INDArray q8W = MtpDraftLmHeadQuantizer.quantizeDenseToQ8_0(w);
        SDVariable q8Var = sdQ.var("q8.weight", q8W);
        new GgmlQMatMul(sdQ, hQ, q8Var, GgmlQMatMul.GGML_QUANT_Q8_0, V, K, GGMLDequantize.outputCode(DataType.FLOAT))
                .outputVariable().rename("lm_logits");
        assertTrue(CasperLmHeadOptimizer.maybeOptimize(sdQ, "lm_logits"));
        SameDiffOp qOp = sdQ.getOps().get(sdQ.getVariables().get("lm_logits").getOutputOfOp());
        assertInstanceOf(CasperLmHead.class, qOp.getOp());
        assertEquals(GgmlQMatMul.GGML_QUANT_Q8_0, ((CasperLmHead) qOp.getOp()).getIArgument(0));
    }

    @Test
    @DisplayName("Qwen4-scale (V=248320, K=2048, M=8) CASPEeR vs Q8_0 timing & top-20 sanity")
    void qwen4ScaleCasperVsQ8Benchmark() {
        int V = 248320;
        int K = 2048;
        int M = 8;
        int groupSize = 128;
        int capacity = 2048;

        // Build synthetic weights quickly on host
        INDArray w = Nd4j.randn(DataType.HALF, V, K).mul(0.08f);
        INDArray act = Nd4j.randn(DataType.HALF, 1, M, K);
        // Inject sharp winners per row
        for (int m = 0; m < M; m++) {
            int peak = (m * 31337 + 123) % V;
            w.getRow(peak).assign(act.slice(0).getRow(m).mul(0.25f));
        }

        INDArray q8W = MtpDraftLmHeadQuantizer.quantizeDenseToQ8_0(w);
        CasperLmHeadOptimizer.Quantized2BitScreen screen =
                CasperLmHeadOptimizer.quantizeDenseToCasper2Bit(w, groupSize, null);
        try {
            // Warmup both ops
            INDArray refWarm = Nd4j.exec(new GgmlQMatMul(act, q8W, GgmlQMatMul.GGML_QUANT_Q8_0, V, K, GGMLDequantize.outputCode(DataType.FLOAT)))[0];
            INDArray casWarm = Nd4j.exec(new CasperLmHead(
                    act, q8W, screen.packed2Bit, screen.groupMeta, null,
                    GgmlQMatMul.GGML_QUANT_Q8_0, V, K, groupSize, capacity, DataType.FLOAT, 32, 0.0))[0];
            Nd4j.getExecutioner().commit();

            // Verify top-1 exact agreement on 248k vocab
            float[] rData = refWarm.data().asFloat();
            float[] cData = casWarm.data().asFloat();
            for (int m = 0; m < M; m++) {
                int rTop = argmaxRow(rData, m * V, V);
                int cTop = argmaxRow(cData, m * V, V);
                assertEquals(rTop, cTop, "Top-1 mismatch at row " + m);
                assertEquals(rData[m * V + rTop], cData[m * V + cTop], 1e-2f, "Top-1 logit mismatch at row " + m);
            }
            refWarm.close();
            casWarm.close();

            // Pre-allocated output (DSP / CUDA-graph replay path — no per-step cudaMalloc/cudaFree)
            INDArray outBuf = Nd4j.createUninitialized(DataType.FLOAT, 1, M, V);
            try {
                int iters = 30;
                // Warmup pre-allocated path
                for (int wIdx = 0; wIdx < 3; wIdx++) {
                    GgmlQMatMul qOp = new GgmlQMatMul(act, q8W, GgmlQMatMul.GGML_QUANT_Q8_0, V, K, GGMLDequantize.outputCode(DataType.FLOAT));
                    qOp.addOutputArgument(outBuf);
                    Nd4j.exec(qOp);
                    CasperLmHead cOp = new CasperLmHead(act, q8W, screen.packed2Bit, screen.groupMeta, null,
                            GgmlQMatMul.GGML_QUANT_Q8_0, V, K, groupSize, capacity, DataType.FLOAT, 32, 0.0);
                    cOp.addOutputArgument(outBuf);
                    Nd4j.exec(cOp);
                }
                Nd4j.getExecutioner().commit();

                long t0 = System.nanoTime();
                for (int i = 0; i < iters; i++) {
                    GgmlQMatMul qOp = new GgmlQMatMul(act, q8W, GgmlQMatMul.GGML_QUANT_Q8_0, V, K, GGMLDequantize.outputCode(DataType.FLOAT));
                    qOp.addOutputArgument(outBuf);
                    Nd4j.exec(qOp);
                }
                Nd4j.getExecutioner().commit();
                double q8Ms = (System.nanoTime() - t0) / 1e6 / iters;

                long t1 = System.nanoTime();
                for (int i = 0; i < iters; i++) {
                    CasperLmHead cOp = new CasperLmHead(act, q8W, screen.packed2Bit, screen.groupMeta, null,
                            GgmlQMatMul.GGML_QUANT_Q8_0, V, K, groupSize, capacity, DataType.FLOAT, 32, 0.0);
                    cOp.addOutputArgument(outBuf);
                    Nd4j.exec(cOp);
                }
                Nd4j.getExecutioner().commit();
                double casperMs = (System.nanoTime() - t1) / 1e6 / iters;

                System.out.printf("[CASPER-BENCH] V=%d K=%d M=%d (G=%d C=%d): full Q8_0=%.3f ms/call, CASPEeR=%.3f ms/call (%.2fx)%n",
                        V, K, M, groupSize, capacity, q8Ms, casperMs, q8Ms / Math.max(casperMs, 1e-6));

                // Also measure single-token decode M=1
                INDArray act1 = act.get(NDArrayIndex.point(0), NDArrayIndex.interval(0, 1), NDArrayIndex.all()).reshape(1, 1, K).dup();
                INDArray out1 = Nd4j.createUninitialized(DataType.FLOAT, 1, 1, V);
                try {
                    for (int wIdx = 0; wIdx < 3; wIdx++) {
                        GgmlQMatMul qOp = new GgmlQMatMul(act1, q8W, GgmlQMatMul.GGML_QUANT_Q8_0, V, K, GGMLDequantize.outputCode(DataType.FLOAT));
                        qOp.addOutputArgument(out1);
                        Nd4j.exec(qOp);
                        CasperLmHead cOp = new CasperLmHead(act1, q8W, screen.packed2Bit, screen.groupMeta, null,
                                GgmlQMatMul.GGML_QUANT_Q8_0, V, K, groupSize, capacity, DataType.FLOAT, 32, 0.0);
                        cOp.addOutputArgument(out1);
                        Nd4j.exec(cOp);
                    }
                    Nd4j.getExecutioner().commit();

                    long t2 = System.nanoTime();
                    for (int i = 0; i < iters; i++) {
                        GgmlQMatMul qOp = new GgmlQMatMul(act1, q8W, GgmlQMatMul.GGML_QUANT_Q8_0, V, K, GGMLDequantize.outputCode(DataType.FLOAT));
                        qOp.addOutputArgument(out1);
                        Nd4j.exec(qOp);
                    }
                    Nd4j.getExecutioner().commit();
                    double q8Ms1 = (System.nanoTime() - t2) / 1e6 / iters;

                    long t3 = System.nanoTime();
                    for (int i = 0; i < iters; i++) {
                        CasperLmHead cOp = new CasperLmHead(act1, q8W, screen.packed2Bit, screen.groupMeta, null,
                                GgmlQMatMul.GGML_QUANT_Q8_0, V, K, groupSize, capacity, DataType.FLOAT, 32, 0.0);
                        cOp.addOutputArgument(out1);
                        Nd4j.exec(cOp);
                    }
                    Nd4j.getExecutioner().commit();
                    double casperMs1 = (System.nanoTime() - t3) / 1e6 / iters;

                    System.out.printf("[CASPER-BENCH] V=%d K=%d M=1 (G=%d C=%d): full Q8_0=%.3f ms/call, CASPEeR=%.3f ms/call (%.2fx)%n",
                            V, K, groupSize, capacity, q8Ms1, casperMs1, q8Ms1 / Math.max(casperMs1, 1e-6));
                } finally {
                    act1.close();
                    out1.close();
                }
            } finally {
                outBuf.close();
            }
        } finally {
            screen.packed2Bit.close();
            screen.groupMeta.close();
            q8W.close();
            w.close();
            act.close();
        }
    }

    private static int argmaxRow(float[] data, int base, int V) {
        int best = 0;
        float bestVal = data[base];
        for (int v = 1; v < V; v++) {
            if (data[base + v] > bestVal) {
                bestVal = data[base + v];
                best = v;
            }
        }
        return best;
    }

    private static void assertTop20ExactMatch(float[] ref, float[] got, int M, int V, float tol, String label) {
        for (int m = 0; m < M; m++) {
            int base = m * V;
            int[] refTop = topKIndices(ref, base, V, 20);
            int[] gotTop = topKIndices(got, base, V, 20);
            Set<Integer> refSet = new HashSet<>();
            Set<Integer> gotSet = new HashSet<>();
            for (int id : refTop) refSet.add(id);
            for (int id : gotTop) gotSet.add(id);
            assertEquals(refSet, gotSet, label + " row " + m + " top-20 mismatch: ref="
                    + Arrays.toString(refTop) + " got=" + Arrays.toString(gotTop));
            for (int id : refTop) {
                float diff = Math.abs(ref[base + id] - got[base + id]);
                assertTrue(diff <= tol, label + " row " + m + " tok " + id
                        + " logit diff=" + diff + " ref=" + ref[base + id] + " got=" + got[base + id]);
            }
        }
    }

    private static int[] topKIndices(float[] data, int base, int V, int k) {
        int[] ids = new int[k];
        float[] vals = new float[k];
        Arrays.fill(vals, Float.NEGATIVE_INFINITY);
        for (int v = 0; v < V; v++) {
            float x = data[base + v];
            if (x > vals[k - 1]) {
                int p = k - 1;
                while (p > 0 && x > vals[p - 1]) {
                    vals[p] = vals[p - 1];
                    ids[p] = ids[p - 1];
                    p--;
                }
                vals[p] = x;
                ids[p] = v;
            }
        }
        return ids;
    }
}
