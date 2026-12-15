/*
 *  ******************************************************************************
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
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies numerical parity of the sm_80+ Tensor Core FlashAttention-2 prefill kernel
 * ({@code fusedGQAPrefillMmaKernel}) and zero-cast mixed-dtype KV cache support
 * ({@code FLOAT32} queries with {@code HALF}/{@code BFLOAT16} KV caches) across both
 * direct {@code dot_product_attention_v2} prefill/decode and windowed in-place
 * {@code onnx_multi_head_attention}.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class FlashAttentionPrefillMmaParityTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Mixed FLOAT32 Q + HALF KV prefill D=64 causal & non-causal")
    public void mixedHalfKvPrefillDim64(Nd4jBackend backend) {
        runDirectMixedKv(DataType.HALF, 1, 96, 192, 8, 2, 64, true, 1e-2, 4101L, "half_d64_causal");
        runDirectMixedKv(DataType.HALF, 2, 64, 140, 8, 2, 64, false, 1e-2, 4102L, "half_d64_noncausal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Mixed FLOAT32 Q + HALF KV prefill D=128 causal")
    public void mixedHalfKvPrefillDim128(Nd4jBackend backend) {
        runDirectMixedKv(DataType.HALF, 1, 80, 144, 4, 2, 128, true, 1e-2, 4201L, "half_d128_causal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Mixed FLOAT32 Q + HALF KV prefill odd headDim=48 causal")
    public void mixedHalfKvPrefillOddDim48(Nd4jBackend backend) {
        runDirectMixedKv(DataType.HALF, 1, 64, 100, 4, 2, 48, true, 1e-2, 4301L, "half_d48_causal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Mixed FLOAT32 Q + BFLOAT16 KV prefill D=64 causal")
    public void mixedBf16KvPrefillDim64(Nd4jBackend backend) {
        runDirectMixedKv(DataType.BFLOAT16, 1, 96, 192, 8, 2, 64, true, 2.5e-2, 4401L, "bf16_d64_causal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Mixed FLOAT32 Q + HALF KV split-K decode seqQ=1 seqKV=1024")
    public void mixedHalfKvSplitDecode(Nd4jBackend backend) {
        runDirectMixedKv(DataType.HALF, 1, 1, 1024, 8, 2, 64, true, 5e-3, 4501L, "half_decode_1024");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("In-place windowed OnnxMultiHeadAttention chunked prefill with HALF KV cache (LFM2.5 shape)")
    public void inPlaceHalfKvChunkedPrefill(Nd4jBackend backend) {
        final int batch = 1;
        final int seqQ = 64;
        final int maxKv = 256;
        final int cachePos = 128;
        final int numQHeads = 32;
        final int numKvHeads = 8;
        final int headDim = 64;
        final double scale = 1.0 / Math.sqrt(headDim);

        Random rng = new Random(4601L);
        float[] qArr = randomFloats(rng, batch * seqQ * numQHeads * headDim, 0.35f);
        float[] curKArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.35f);
        float[] curVArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.35f);
        float[] pastKArr = randomFloats(rng, batch * numKvHeads * maxKv * headDim, 0.35f);
        float[] pastVArr = randomFloats(rng, batch * numKvHeads * maxKv * headDim, 0.35f);

        INDArray q = Nd4j.create(qArr, new long[]{batch, seqQ, numQHeads * headDim}, DataType.FLOAT);
        INDArray curK = Nd4j.create(curKArr, new long[]{batch, seqQ, numKvHeads * headDim}, DataType.FLOAT);
        INDArray curV = Nd4j.create(curVArr, new long[]{batch, seqQ, numKvHeads * headDim}, DataType.FLOAT);
        // Past KV caches stored in BHSD HALF layout [batch, kvHeads, maxKv, headDim].
        INDArray pastK = Nd4j.create(pastKArr, new long[]{batch, numKvHeads, maxKv, headDim}, DataType.FLOAT)
                .castTo(DataType.HALF);
        INDArray pastV = Nd4j.create(pastVArr, new long[]{batch, numKvHeads, maxKv, headDim}, DataType.FLOAT)
                .castTo(DataType.HALF);
        INDArray pos = Nd4j.createFromArray(new long[]{cachePos});

        // Build reference K/V in BSHD [batch, cachePos + seqQ, kvHeads, headDim] using quantized past + float window.
        float[] pastKQuant = pastK.castTo(DataType.FLOAT).data().asFloat();
        float[] pastVQuant = pastV.castTo(DataType.FLOAT).data().asFloat();
        int writtenKv = cachePos + seqQ;
        double[] refK = new double[batch * writtenKv * numKvHeads * headDim];
        double[] refV = new double[batch * writtenKv * numKvHeads * headDim];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < cachePos; t++) {
                for (int h = 0; h < numKvHeads; h++) {
                    for (int d = 0; d < headDim; d++) {
                        int srcIdx = ((b * numKvHeads + h) * maxKv + t) * headDim + d;
                        int dstIdx = ((b * writtenKv + t) * numKvHeads + h) * headDim + d;
                        refK[dstIdx] = pastKQuant[srcIdx];
                        refV[dstIdx] = pastVQuant[srcIdx];
                    }
                }
            }
            for (int t = 0; t < seqQ; t++) {
                for (int h = 0; h < numKvHeads; h++) {
                    for (int d = 0; d < headDim; d++) {
                        int srcIdx = ((b * seqQ + t) * numKvHeads + h) * headDim + d;
                        int dstIdx = ((b * writtenKv + (cachePos + t)) * numKvHeads + h) * headDim + d;
                        refK[dstIdx] = curKArr[srcIdx];
                        refV[dstIdx] = curVArr[srcIdx];
                    }
                }
            }
        }
        double[] refQ = toDouble(qArr);
        double[] expected = referenceBshd(refQ, refK, refV, batch, seqQ, writtenKv,
                numQHeads, numKvHeads, headDim, scale, true, cachePos);

        INDArray[] outs = Nd4j.exec(new OnnxMultiHeadAttention(
                q, curK, curV, null, pastK, pastV, pos, numQHeads, scale, true));
        float[] actual = outs[0].data().asFloat();
        assertClose(expected, actual, 1.5e-2, "inPlaceHalfKvChunkedPrefill");
    }

    private void runDirectMixedKv(DataType kvType, int batch, int seqQ, int seqKV,
                                  int numQHeads, int numKvHeads, int headDim,
                                  boolean causal, double tol, long seed, String label) {
        double scale = 1.0 / Math.sqrt(headDim);
        Random rng = new Random(seed);
        float[] qData = randomFloats(rng, batch * seqQ * numQHeads * headDim, 0.35f);
        float[] kData = randomFloats(rng, batch * seqKV * numKvHeads * headDim, 0.35f);
        float[] vData = randomFloats(rng, batch * seqKV * numKvHeads * headDim, 0.35f);

        INDArray q = Nd4j.create(qData, new long[]{batch, seqQ, numQHeads, headDim}, DataType.FLOAT);
        INDArray k = Nd4j.create(kData, new long[]{batch, seqKV, numKvHeads, headDim}, DataType.FLOAT).castTo(kvType);
        INDArray v = Nd4j.create(vData, new long[]{batch, seqKV, numKvHeads, headDim}, DataType.FLOAT).castTo(kvType);
        INDArray out = Nd4j.create(DataType.FLOAT, batch, seqQ, numQHeads, headDim);

        // dot_product_attention_v2 input order: (query, value, key)
        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(q, v, k)
                .addOutputs(out)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(causal)
                .build();
        Nd4j.exec(op);

        double[] kQuant = toDouble(k.castTo(DataType.FLOAT).data().asFloat());
        double[] vQuant = toDouble(v.castTo(DataType.FLOAT).data().asFloat());
        int qOffset = Math.max(0, seqKV - seqQ);
        double[] expected = referenceBshd(toDouble(qData), kQuant, vQuant, batch, seqQ, seqKV,
                numQHeads, numKvHeads, headDim, scale, causal, qOffset);
        assertClose(expected, out.data().asFloat(), tol, label);
    }

    private static double[] referenceBshd(double[] q, double[] k, double[] v,
                                          int batch, int seqQ, int seqKV,
                                          int numQHeads, int numKvHeads, int headDim,
                                          double scale, boolean causal, int qPosOffset) {
        int hpk = numQHeads / numKvHeads;
        double[] out = new double[batch * seqQ * numQHeads * headDim];
        double[] scores = new double[seqKV];
        for (int b = 0; b < batch; b++) {
            for (int qi = 0; qi < seqQ; qi++) {
                int qPos = qPosOffset + qi;
                int maxKv = causal ? Math.min(qPos + 1, seqKV) : seqKV;
                for (int qh = 0; qh < numQHeads; qh++) {
                    int kvh = qh / hpk;
                    int qBase = ((b * seqQ + qi) * numQHeads + qh) * headDim;
                    double maxScore = Double.NEGATIVE_INFINITY;
                    for (int kv = 0; kv < maxKv; kv++) {
                        int kBase = ((b * seqKV + kv) * numKvHeads + kvh) * headDim;
                        double dot = 0.0;
                        for (int d = 0; d < headDim; d++) dot += q[qBase + d] * k[kBase + d];
                        double sc = dot * scale;
                        scores[kv] = sc;
                        if (sc > maxScore) maxScore = sc;
                    }
                    double sum = 0.0;
                    for (int kv = 0; kv < maxKv; kv++) {
                        double w = Math.exp(scores[kv] - maxScore);
                        scores[kv] = w;
                        sum += w;
                    }
                    int oBase = qBase;
                    for (int d = 0; d < headDim; d++) {
                        double acc = 0.0;
                        for (int kv = 0; kv < maxKv; kv++) {
                            int vBase = ((b * seqKV + kv) * numKvHeads + kvh) * headDim;
                            acc += scores[kv] * v[vBase + d];
                        }
                        out[oBase + d] = sum > 0.0 ? acc / sum : 0.0;
                    }
                }
            }
        }
        return out;
    }

    private static float[] randomFloats(Random rng, int n, float scale) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (rng.nextGaussian() * scale);
        return a;
    }

    private static double[] toDouble(float[] a) {
        double[] d = new double[a.length];
        for (int i = 0; i < a.length; i++) d[i] = a[i];
        return d;
    }

    private static void assertClose(double[] expected, float[] actual, double tol, String label) {
        double maxAbs = 0.0;
        int worstIdx = -1;
        for (int i = 0; i < expected.length; i++) {
            float got = actual[i];
            assertFalse(Float.isNaN(got) || Float.isInfinite(got),
                    label + ": non-finite output at idx=" + i + " got=" + got);
            double diff = Math.abs(expected[i] - got);
            if (diff > maxAbs) {
                maxAbs = diff;
                worstIdx = i;
            }
        }
        assertTrue(maxAbs <= tol,
                label + ": maxAbsDiff=" + maxAbs + " > tol=" + tol + " at idx=" + worstIdx
                        + " expected=" + (worstIdx >= 0 ? expected[worstIdx] : 0)
                        + " actual=" + (worstIdx >= 0 ? actual[worstIdx] : 0));
    }
}
