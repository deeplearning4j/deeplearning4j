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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SlidingWindowAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies the FlashAttention-2 Q-tiled GQA prefill kernel ({@code fusedGQAPrefillKernel} in
 * {@code FlashAttentionHelper.cu}, dispatched for {@code seqQ >= 32}) against a double-precision
 * reference oracle across all head-dimension register specializations (64, 128, 256, plus odd
 * asymmetric {@code headDim != valueDim}), dtypes (FLOAT, HALF, BFLOAT16), partial Q-tile tails,
 * causal/non-causal masking, sliding windows, broadcast additive bias (with {@code -inf} entries),
 * in-place KV cache windows, and non-contiguous permuted views.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
@DisplayName("Fused GQA Q-tiled prefill kernel parity and performance")
public class FusedGqaPrefillParityTest extends BaseNd4jTestWithBackends {

    private static final double FLOAT_TOL = 1e-4;
    private static final double HALF_TOL = 6e-3;
    private static final double BF16_TOL = 3e-2;

    private static double tolFor(DataType dtype) {
        if (dtype == DataType.HALF) return HALF_TOL;
        if (dtype == DataType.BFLOAT16) return BF16_TOL;
        return FLOAT_TOL;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefill headDim=64 partial Q-tile tail (seqQ=100, seqKV=160), causal & non-causal, FP32/HALF/BF16")
    public void prefillHeadDim64PartialTile(Nd4jBackend backend) {
        for (DataType dt : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            runPrefillParity(dt, 2, 100, 160, 8, 2, 64, 64, true, 0, false, false, 101L + dt.ordinal());
            runPrefillParity(dt, 2, 100, 160, 8, 2, 64, 64, false, 0, false, false, 201L + dt.ordinal());
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefill headDim=128 specialization (seqQ=64, seqKV=130), causal, FP32/HALF/BF16")
    public void prefillHeadDim128(Nd4jBackend backend) {
        for (DataType dt : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            runPrefillParity(dt, 2, 64, 130, 8, 2, 128, 128, true, 0, false, false, 301L + dt.ordinal());
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefill headDim=256 specialization (seqQ=64, seqKV=96), causal, FP32/HALF/BF16")
    public void prefillHeadDim256(Nd4jBackend backend) {
        for (DataType dt : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            runPrefillParity(dt, 1, 64, 96, 4, 2, 256, 256, true, 0, false, false, 401L + dt.ordinal());
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefill odd asymmetric headDim=57, valueDim=73, seqQ=35, causal & non-causal")
    public void prefillOddAsymmetricDims(Nd4jBackend backend) {
        runPrefillParity(DataType.FLOAT, 2, 35, 100, 6, 2, 57, 73, true, 0, false, false, 501L);
        runPrefillParity(DataType.FLOAT, 2, 35, 100, 6, 2, 57, 73, false, 0, false, false, 502L);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefill with broadcast attention bias including -inf entries (seqQ=70, seqKV=140)")
    public void prefillWithBroadcastBiasAndInf(Nd4jBackend backend) {
        runPrefillParity(DataType.FLOAT, 2, 70, 140, 8, 2, 64, 64, true, 0, true, false, 601L);
        runPrefillParity(DataType.HALF, 2, 70, 140, 8, 2, 64, 64, true, 0, true, false, 602L);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefill with causal sliding window (windowSize=24, seqQ=96, seqKV=160)")
    public void prefillWithSlidingWindow(Nd4jBackend backend) {
        runPrefillParity(DataType.FLOAT, 2, 96, 160, 8, 2, 64, 64, true, 24, false, false, 701L);
        runPrefillParity(DataType.HALF, 2, 96, 160, 8, 2, 64, 64, true, 24, false, false, 702L);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefill with non-contiguous permuted BHSD->BSHD views (seqQ=80, seqKV=128)")
    public void prefillPermutedViews(Nd4jBackend backend) {
        runPrefillParity(DataType.FLOAT, 2, 80, 128, 8, 2, 64, 64, true, 0, false, true, 801L);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefill in-place KV cache window ignores unwritten suffix and attends written prefix + window")
    public void prefillInPlaceKvCacheWindow(Nd4jBackend backend) {
        int batch = 1, seqQ = 64, maxSeq = 256, cachePos = 96, numHeads = 8, numKvHeads = 2, headDim = 64;
        double scale = 1.0 / Math.sqrt(headDim);
        INDArray q = randomRounded(901L, DataType.FLOAT, batch, seqQ, numHeads, headDim);
        INDArray kNew = randomRounded(902L, DataType.FLOAT, batch, seqQ, numKvHeads, headDim);
        INDArray vNew = randomRounded(903L, DataType.FLOAT, batch, seqQ, numKvHeads, headDim);
        INDArray kCache = randomRounded(904L, DataType.FLOAT, batch, maxSeq, numKvHeads, headDim);
        INDArray vCache = randomRounded(905L, DataType.FLOAT, batch, maxSeq, numKvHeads, headDim);

        // Poison unwritten suffix [cachePos + seqQ, maxSeq) with huge values to prove it is never attended.
        kCache.get(NDArrayIndex.all(),
                NDArrayIndex.interval(cachePos + seqQ, maxSeq),
                NDArrayIndex.all(),
                NDArrayIndex.all()).assign(1e4f);
        vCache.get(NDArrayIndex.all(),
                NDArrayIndex.interval(cachePos + seqQ, maxSeq),
                NDArrayIndex.all(),
                NDArrayIndex.all()).assign(1e4f);

        // Build expected effective KV prefix [0, cachePos + seqQ) before in-place write.
        int writtenKV = cachePos + seqQ;
        double[] kEff = new double[batch * writtenKV * numKvHeads * headDim];
        double[] vEff = new double[batch * writtenKV * numKvHeads * headDim];
        double[] kCacheFlat = toFlatDouble(kCache);
        double[] vCacheFlat = toFlatDouble(vCache);
        double[] kNewFlat = toFlatDouble(kNew);
        double[] vNewFlat = toFlatDouble(vNew);
        for (int b = 0; b < batch; b++) {
            for (int j = 0; j < writtenKV; j++) {
                for (int kv = 0; kv < numKvHeads; kv++) {
                    for (int d = 0; d < headDim; d++) {
                        int dst = ((b * writtenKV + j) * numKvHeads + kv) * headDim + d;
                        if (j >= cachePos) {
                            int src = ((b * seqQ + (j - cachePos)) * numKvHeads + kv) * headDim + d;
                            kEff[dst] = kNewFlat[src];
                            vEff[dst] = vNewFlat[src];
                        } else {
                            int src = ((b * maxSeq + j) * numKvHeads + kv) * headDim + d;
                            kEff[dst] = kCacheFlat[src];
                            vEff[dst] = vCacheFlat[src];
                        }
                    }
                }
            }
        }
        double[] expected = reference(toFlatDouble(q), kEff, vEff, null,
                batch, seqQ, writtenKV, numHeads, numKvHeads, headDim, headDim,
                scale, true, 0, cachePos);

        INDArray pos = Nd4j.scalar(DataType.INT64, (long) cachePos);
        INDArray out;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable qVar = sd.placeHolder("q", DataType.FLOAT, batch, seqQ, numHeads, headDim);
            SDVariable kNewVar = sd.placeHolder("kNew", DataType.FLOAT, batch, seqQ, numKvHeads, headDim);
            SDVariable vNewVar = sd.placeHolder("vNew", DataType.FLOAT, batch, seqQ, numKvHeads, headDim);
            SDVariable kCacheVar = sd.placeHolder("kCache", DataType.FLOAT, batch, maxSeq, numKvHeads, headDim);
            SDVariable vCacheVar = sd.placeHolder("vCache", DataType.FLOAT, batch, maxSeq, numKvHeads, headDim);
            SDVariable posVar = sd.placeHolder("pos", DataType.INT64);
            DotProductAttentionV2 dpa = new DotProductAttentionV2(
                    sd, qVar, vNewVar, kNewVar, null, null,
                    kCacheVar, vCacheVar, posVar, null,
                    scale, 0.0, true, false);
            SDVariable attnOut = dpa.outputVariables()[0];
            Map<String, INDArray> ph = new HashMap<>();
            ph.put("q", q);
            ph.put("kNew", kNew);
            ph.put("vNew", vNew);
            ph.put("kCache", kCache);
            ph.put("vCache", vCache);
            ph.put("pos", pos);
            out = sd.output(ph, attnOut.name()).get(attnOut.name()).dup('c');
        }

        assertClose(expected, out, FLOAT_TOL, "prefillInPlaceKvCacheWindow");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Prefill LFM2.5-scale chunk (seqQ=2048, seqKV=24576, 32 qHeads, 8 kvHeads, headDim=64) timing smoke")
    public void prefillLfm25ChunkTimingSmoke(Nd4jBackend backend) {
        int batch = 1, seqQ = 2048, seqKV = 24576, numHeads = 32, numKvHeads = 8, headDim = 64;
        double scale = 1.0 / Math.sqrt(headDim);
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, numHeads, headDim).muli(0.1f);
        INDArray k = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, headDim).muli(0.1f);
        INDArray v = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, headDim).muli(0.1f);
        INDArray out = Nd4j.create(DataType.FLOAT, batch, seqQ, numHeads, headDim);

        DynamicCustomOp op = DynamicCustomOp.builder("grouped_query_attention")
                .addInputs(q, k, v)
                .addOutputs(out)
                .addFloatingPointArguments(scale)
                .addBooleanArguments(true)
                .addIntegerArguments(numHeads, numKvHeads)
                .build();

        // Warmup
        Nd4j.exec(op);
        Nd4j.getExecutioner().commit();

        long t0 = System.nanoTime();
        Nd4j.exec(op);
        Nd4j.getExecutioner().commit();
        long t1 = System.nanoTime();
        Nd4j.exec(op);
        Nd4j.getExecutioner().commit();
        long t2 = System.nanoTime();

        double ms1 = (t1 - t0) / 1e6;
        double ms2 = (t2 - t1) / 1e6;
        System.out.printf("FusedGqaPrefillParityTest LFM2.5 chunk (seqQ=%d, seqKV=%d, H=%d/%d, D=%d): run1=%.2f ms, run2=%.2f ms%n",
                seqQ, seqKV, numHeads, numKvHeads, headDim, ms1, ms2);

        float sample0 = out.getFloat(0, 0, 0, 0);
        float sampleLast = out.getFloat(0, seqQ - 1, numHeads - 1, headDim - 1);
        assertFalse(Float.isNaN(sample0) || Float.isInfinite(sample0), "First output element must be finite");
        assertFalse(Float.isNaN(sampleLast) || Float.isInfinite(sampleLast), "Last output element must be finite");
    }

    private void runPrefillParity(DataType dtype, int batch, int seqQ, int seqKV,
                                  int numHeads, int numKvHeads, int headDim, int valueDim,
                                  boolean causal, int windowSize, boolean withBias, boolean permutedViews,
                                  long seed) {
        double scale = 1.0 / Math.sqrt(headDim);
        INDArray qContig = randomRounded(seed, dtype, batch, seqQ, numHeads, headDim);
        INDArray kContig = randomRounded(seed + 1, dtype, batch, seqKV, numKvHeads, headDim);
        INDArray vContig = randomRounded(seed + 2, dtype, batch, seqKV, numKvHeads, valueDim);

        INDArray q = permutedViews ? qContig.permute(0, 2, 1, 3).dup('c').permute(0, 2, 1, 3) : qContig;
        INDArray k = permutedViews ? kContig.permute(0, 2, 1, 3).dup('c').permute(0, 2, 1, 3) : kContig;
        INDArray v = permutedViews ? vContig.permute(0, 2, 1, 3).dup('c').permute(0, 2, 1, 3) : vContig;

        INDArray bias = null;
        double[] biasFlat = null;
        if (withBias) {
            Random br = new Random(seed + 77);
            double[] raw = new double[seqQ * seqKV];
            for (int qi = 0; qi < seqQ; qi++) {
                for (int kj = 0; kj < seqKV; kj++) {
                    // Mix small additive biases and explicit -inf exclusions (keeping key 0 unmasked).
                    raw[qi * seqKV + kj] = (kj > 0 && br.nextDouble() < 0.25)
                            ? Double.NEGATIVE_INFINITY
                            : (br.nextDouble() - 0.5) * 0.4;
                }
            }
            bias = Nd4j.createFromArray(raw).reshape('c', 1, 1, seqQ, seqKV).castTo(dtype);
            biasFlat = toFlatDouble(bias);
        }

        int queryOffset = Math.max(seqKV - seqQ, 0);
        double[] expected = reference(toFlatDouble(qContig), toFlatDouble(kContig), toFlatDouble(vContig),
                biasFlat, batch, seqQ, seqKV, numHeads, numKvHeads, headDim, valueDim,
                scale, causal, windowSize, queryOffset);

        INDArray out;
        if (windowSize > 0) {
            out = Nd4j.exec(new SlidingWindowAttention(q, k, v, windowSize, numHeads, numKvHeads, scale))[0];
        } else if (bias != null) {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable qVar = sd.placeHolder("q", dtype, batch, seqQ, numHeads, headDim);
                SDVariable kVar = sd.placeHolder("k", dtype, batch, seqKV, numKvHeads, headDim);
                SDVariable vVar = sd.placeHolder("v", dtype, batch, seqKV, numKvHeads, valueDim);
                SDVariable bVar = sd.placeHolder("bias", dtype, 1, 1, seqQ, seqKV);
                DotProductAttentionV2 dpa = new DotProductAttentionV2(
                        sd, qVar, vVar, kVar, null, null,
                        null, null, null, bVar,
                        scale, 0.0, causal, false);
                SDVariable attnOut = dpa.outputVariables()[0];
                Map<String, INDArray> ph = new HashMap<>();
                ph.put("q", q);
                ph.put("k", k);
                ph.put("v", v);
                ph.put("bias", bias);
                out = sd.output(ph, attnOut.name()).get(attnOut.name()).dup('c');
            }
        } else {
            out = Nd4j.create(dtype, batch, seqQ, numHeads, valueDim);
            DynamicCustomOp op = DynamicCustomOp.builder("grouped_query_attention")
                    .addInputs(q, k, v)
                    .addOutputs(out)
                    .addFloatingPointArguments(scale)
                    .addBooleanArguments(causal)
                    .addIntegerArguments(numHeads, numKvHeads)
                    .build();
            Nd4j.exec(op);
        }

        String label = String.format("dt=%s B=%d Q=%d KV=%d H=%d/%d D=%d/%d causal=%s win=%d bias=%s view=%s",
                dtype, batch, seqQ, seqKV, numHeads, numKvHeads, headDim, valueDim, causal, windowSize, withBias, permutedViews);
        assertClose(expected, out, tolFor(dtype), label);
    }

    private static INDArray randomRounded(long seed, DataType dtype, long... shape) {
        long len = 1;
        for (long s : shape) len *= s;
        Random r = new Random(seed);
        double[] vals = new double[(int) len];
        for (int i = 0; i < vals.length; i++) {
            vals[i] = r.nextGaussian() * 0.5;
        }
        return Nd4j.createFromArray(vals).reshape('c', shape).castTo(dtype);
    }

    private static double[] toFlatDouble(INDArray arr) {
        INDArray f64 = arr.castTo(DataType.DOUBLE).dup('c');
        return f64.data().asDouble();
    }

    private static double[] reference(double[] q, double[] k, double[] v, double[] bias2d,
                                      int batch, int seqQ, int seqKV, int numHeads, int numKvHeads,
                                      int headDim, int valueDim, double scale, boolean causal,
                                      int windowSize, int queryOffset) {
        int headsPerKv = numHeads / numKvHeads;
        double[] out = new double[batch * seqQ * numHeads * valueDim];
        double[] scores = new double[seqKV];
        for (int b = 0; b < batch; b++) {
            for (int qi = 0; qi < seqQ; qi++) {
                int qPos = queryOffset + qi;
                for (int h = 0; h < numHeads; h++) {
                    int kvh = h / headsPerKv;
                    int qBase = ((b * seqQ + qi) * numHeads + h) * headDim;
                    double maxScore = Double.NEGATIVE_INFINITY;
                    for (int kj = 0; kj < seqKV; kj++) {
                        boolean excluded;
                        if (causal) {
                            excluded = (kj > qPos) || (windowSize > 0 && kj <= qPos - windowSize);
                        } else {
                            excluded = windowSize > 0 && Math.abs(qPos - kj) >= windowSize;
                        }
                        if (excluded) {
                            scores[kj] = Double.NEGATIVE_INFINITY;
                            continue;
                        }
                        int kBase = ((b * seqKV + kj) * numKvHeads + kvh) * headDim;
                        double dot = 0.0;
                        for (int d = 0; d < headDim; d++) {
                            dot += q[qBase + d] * k[kBase + d];
                        }
                        double s = dot * scale;
                        if (bias2d != null) {
                            s += bias2d[qi * seqKV + kj];
                        }
                        scores[kj] = s;
                        if (s > maxScore) maxScore = s;
                    }
                    double sumExp = 0.0;
                    for (int kj = 0; kj < seqKV; kj++) {
                        if (scores[kj] == Double.NEGATIVE_INFINITY || maxScore == Double.NEGATIVE_INFINITY) {
                            scores[kj] = 0.0;
                        } else {
                            scores[kj] = Math.exp(scores[kj] - maxScore);
                            sumExp += scores[kj];
                        }
                    }
                    int oBase = ((b * seqQ + qi) * numHeads + h) * valueDim;
                    if (sumExp > 0.0) {
                        double invSum = 1.0 / sumExp;
                        for (int d = 0; d < valueDim; d++) {
                            double acc = 0.0;
                            for (int kj = 0; kj < seqKV; kj++) {
                                double w = scores[kj] * invSum;
                                if (w != 0.0) {
                                    int vBase = ((b * seqKV + kj) * numKvHeads + kvh) * valueDim;
                                    acc += w * v[vBase + d];
                                }
                            }
                            out[oBase + d] = acc;
                        }
                    }
                }
            }
        }
        return out;
    }

    private static void assertClose(double[] expected, INDArray actualArr, double tol, String label) {
        double[] actual = toFlatDouble(actualArr);
        double maxAbsDiff = 0.0;
        double maxRelDiff = 0.0;
        int worstIdx = -1;
        for (int i = 0; i < expected.length; i++) {
            double e = expected[i];
            double a = actual[i];
            assertFalse(Double.isNaN(a) || Double.isInfinite(a),
                    label + " non-finite output at index " + i + ": " + a);
            double diff = Math.abs(e - a);
            double denom = Math.max(1.0, Math.abs(e));
            double rel = diff / denom;
            if (rel > maxRelDiff) {
                maxRelDiff = rel;
                maxAbsDiff = diff;
                worstIdx = i;
            }
        }
        assertTrue(maxRelDiff <= tol,
                String.format("%s exceeded tol=%.6g: maxRel=%.6g (abs=%.6g) at idx=%d (expected=%.6g, actual=%.6g)",
                        label, tol, maxRelDiff, maxAbsDiff, worstIdx,
                        worstIdx >= 0 ? expected[worstIdx] : 0.0,
                        worstIdx >= 0 ? actual[worstIdx] : 0.0));
    }
}
