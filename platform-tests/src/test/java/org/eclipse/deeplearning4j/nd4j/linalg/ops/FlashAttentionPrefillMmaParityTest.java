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

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashMap;
import java.util.Map;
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
    @DisplayName("Mixed FLOAT32 Q + HALF/BF16 KV prefill D=512 & odd D=320 (Gemma-4 global attention)")
    public void mixedKvPrefillDim512(Nd4jBackend backend) {
        runDirectMixedKv(DataType.HALF, 1, 96, 160, 8, 2, 512, true, 1.5e-2, 4451L, "half_d512_causal");
        runDirectMixedKv(DataType.HALF, 1, 64, 128, 8, 2, 512, false, 1.5e-2, 4452L, "half_d512_noncausal");
        runDirectMixedKv(DataType.BFLOAT16, 1, 96, 160, 8, 2, 512, true, 3.5e-2, 4453L, "bf16_d512_causal");
        runDirectMixedKv(DataType.HALF, 1, 64, 96, 4, 2, 320, true, 1.5e-2, 4454L, "half_d320_causal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Mixed FLOAT32 Q + HALF KV split-K decode seqQ=1 seqKV=1024")
    public void mixedHalfKvSplitDecode(Nd4jBackend backend) {
        runDirectMixedKv(DataType.HALF, 1, 1, 1024, 8, 2, 64, true, 5e-3, 4501L, "half_decode_1024");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA-grouped Split-KV decode parity (LFM2.5 G=4 D=64, Qwen3 G=2/4/8 D=128, 64-split, multi-batch)")
    public void gqaGroupedSplitDecodeLfm25AndQwen3Shapes(Nd4jBackend backend) {
        // LFM2.5 shape: 32 Q heads, 8 KV heads (G=4), headDim=64, seqKV=2048 -> (kG=4, kDimCols=2)
        runDirectMixedKv(DataType.FLOAT, 1, 1, 2048, 32, 8, 64, true, 1e-4, 4510L, "f32_gqa4_d64_2048");
        runDirectMixedKv(DataType.HALF, 1, 1, 2048, 32, 8, 64, true, 5e-3, 4511L, "half_gqa4_d64_2048");
        // Qwen3-0.6B/1.7B/4B 2:1 GQA shape: 16 Q heads, 8 KV heads (G=2), headDim=128 -> (kG=2, kDimCols=4)
        runDirectMixedKv(DataType.HALF, 1, 1, 2048, 16, 8, 128, true, 5e-3, 4515L, "half_gqa2_d128_2048");
        // Llama3 / Qwen3-8B 4:1 GQA shape: 32 Q heads, 8 KV heads (G=4), headDim=128 -> (kG=4, kDimCols=4)
        runDirectMixedKv(DataType.HALF, 1, 1, 2048, 32, 8, 128, true, 5e-3, 4516L, "half_gqa4_d128_2048");
        // Qwen3 / Llama-3 8:1 GQA shape: 32 Q heads, 4 KV heads (G=8), headDim=128 -> (kG=8, kDimCols=4)
        runDirectMixedKv(DataType.FLOAT, 1, 1, 2048, 32, 4, 128, true, 1e-4, 4512L, "f32_gqa8_d128_2048");
        runDirectMixedKv(DataType.HALF, 1, 1, 2048, 32, 4, 128, true, 5e-3, 4513L, "half_gqa8_d128_2048");
        // Long-KV 64-split path (seqKV=8192 -> numSplits in 33..64, exercises 2-element warp combine)
        runDirectMixedKv(DataType.FLOAT, 1, 1, 8192, 32, 8, 64, true, 1e-4, 4517L, "f32_gqa4_d64_8192_64split");
        runDirectMixedKv(DataType.HALF, 1, 1, 8192, 32, 8, 64, true, 5e-3, 4518L, "half_gqa4_d64_8192_64split");
        runDirectMixedKv(DataType.HALF, 1, 1, 8192, 32, 4, 128, true, 5e-3, 4519L, "half_gqa8_d128_8192_64split");
        // Multi-batch GQA Split-KV decode
        runDirectMixedKv(DataType.FLOAT, 2, 1, 1024, 16, 4, 64, true, 1e-4, 4514L, "f32_b2_gqa4_d64_1024");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA-grouped Split-KV decode with sparse cachePos (empty splits) and attention bias")
    public void gqaGroupedSplitDecodeSparseCacheAndBias(Nd4jBackend backend) {
        // Large KV capacity (2048 -> triggers Split-KV with up to 24-32 splits) but only cachePos=7
        // written so most splits have splitStart >= splitEnd and must emit empty partials cleanly.
        runInPlaceWindowedDecode(DataType.HALF, 1, 2048, 7, 32, 8, 64, false, 5e-3, 4520L, "sparse_cache_pos7_half");
        runInPlaceWindowedDecode(DataType.FLOAT, 1, 2048, 7, 32, 4, 128, false, 1e-4, 4521L, "sparse_cache_pos7_gqa8_f32");
        // Populated long cache with per-head attention bias across all G=4 heads
        runInPlaceWindowedDecode(DataType.FLOAT, 1, 2048, 1500, 32, 8, 64, true, 1e-4, 4522L, "long_cache_pos1500_bias_f32");
    }

    private void runInPlaceWindowedDecode(DataType kvType, int batch, int maxKv, int cachePos,
                                          int numQHeads, int numKvHeads, int headDim,
                                          boolean withBias, double tol, long seed, String label) {
        final int seqQ = 1;
        final double scale = 1.0 / Math.sqrt(headDim);
        Random rng = new Random(seed);
        float[] qArr = randomFloats(rng, batch * seqQ * numQHeads * headDim, 0.35f);
        float[] curKArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.35f);
        float[] curVArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.35f);
        float[] pastKArr = randomFloats(rng, batch * numKvHeads * maxKv * headDim, 0.35f);
        float[] pastVArr = randomFloats(rng, batch * numKvHeads * maxKv * headDim, 0.35f);
        float[] biasArr = withBias ? randomFloats(rng, batch * numQHeads * seqQ * maxKv, 0.25f) : null;

        INDArray q = Nd4j.create(qArr, new long[]{batch, seqQ, numQHeads * headDim}, DataType.FLOAT);
        INDArray curK = Nd4j.create(curKArr, new long[]{batch, seqQ, numKvHeads * headDim}, DataType.FLOAT);
        INDArray curV = Nd4j.create(curVArr, new long[]{batch, seqQ, numKvHeads * headDim}, DataType.FLOAT);
        INDArray pastK = Nd4j.create(pastKArr, new long[]{batch, numKvHeads, maxKv, headDim}, DataType.FLOAT).castTo(kvType);
        INDArray pastV = Nd4j.create(pastVArr, new long[]{batch, numKvHeads, maxKv, headDim}, DataType.FLOAT).castTo(kvType);
        INDArray pos = Nd4j.createFromArray(new long[]{cachePos});
        INDArray bias = withBias
                ? Nd4j.create(biasArr, new long[]{batch, numQHeads, seqQ, maxKv}, DataType.FLOAT)
                : null;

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
            for (int h = 0; h < numKvHeads; h++) {
                for (int d = 0; d < headDim; d++) {
                    int srcIdx = (b * numKvHeads + h) * headDim + d;
                    int dstIdx = ((b * writtenKv + cachePos) * numKvHeads + h) * headDim + d;
                    refK[dstIdx] = curKArr[srcIdx];
                    refV[dstIdx] = curVArr[srcIdx];
                }
            }
        }

        double[] expected = new double[batch * numQHeads * headDim];
        int hpk = numQHeads / numKvHeads;
        double[] scores = new double[writtenKv];
        for (int b = 0; b < batch; b++) {
            for (int qh = 0; qh < numQHeads; qh++) {
                int kvh = qh / hpk;
                int qBase = (b * numQHeads + qh) * headDim;
                double maxScore = Double.NEGATIVE_INFINITY;
                for (int kv = 0; kv < writtenKv; kv++) {
                    int kBase = ((b * writtenKv + kv) * numKvHeads + kvh) * headDim;
                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++) dot += qArr[qBase + d] * refK[kBase + d];
                    double sc = dot * scale;
                    if (withBias) {
                        sc += biasArr[((b * numQHeads + qh) * maxKv) + kv];
                    }
                    scores[kv] = sc;
                    if (sc > maxScore) maxScore = sc;
                }
                double sum = 0.0;
                for (int kv = 0; kv < writtenKv; kv++) {
                    double w = Math.exp(scores[kv] - maxScore);
                    scores[kv] = w;
                    sum += w;
                }
                for (int d = 0; d < headDim; d++) {
                    double acc = 0.0;
                    for (int kv = 0; kv < writtenKv; kv++) {
                        int vBase = ((b * writtenKv + kv) * numKvHeads + kvh) * headDim;
                        acc += scores[kv] * refV[vBase + d];
                    }
                    expected[qBase + d] = sum > 0.0 ? acc / sum : 0.0;
                }
            }
        }

        INDArray[] outs = Nd4j.exec(new OnnxMultiHeadAttention(
                q, curK, curV, bias, pastK, pastV, pos, numQHeads, scale, true));
        assertClose(expected, outs[0].data().asFloat(), tol, label);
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

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Mixed FLOAT32 Q + BFLOAT16/HALF KV prefill D=256 causal & non-causal (Qwen3.8 GQA geometry)")
    public void mixedKvPrefillDim256(Nd4jBackend backend) {
        runDirectMixedKv(DataType.BFLOAT16, 1, 96, 160, 24, 4, 256, true, 3.5e-2, 4701L, "bf16_d256_causal");
        runDirectMixedKv(DataType.BFLOAT16, 1, 64, 128, 24, 4, 256, false, 3.5e-2, 4702L, "bf16_d256_noncausal");
        runDirectMixedKv(DataType.HALF, 1, 96, 160, 24, 4, 256, true, 1.5e-2, 4703L, "half_d256_causal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Pure BFLOAT16 Q/K/V prefill D=256 causal & non-causal (Qwen3.8 exact dtype)")
    public void pureBf16PrefillDim256(Nd4jBackend backend) {
        runDirectSameDtype(DataType.BFLOAT16, 1, 128, 256, 24, 4, 256, true, 4.0e-2, 4711L, "pure_bf16_d256_causal");
        runDirectSameDtype(DataType.BFLOAT16, 1, 96, 160, 24, 4, 256, false, 4.0e-2, 4712L, "pure_bf16_d256_noncausal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Long prefill seqQ=576 8-warp 96KB SMEM D=256 and D=512 (Gemma-4 & Qwen3.6)")
    public void longPrefill8WarpDim256And512(Nd4jBackend backend) {
        // Exercises fusedGQAPrefillMmaKernel<..., D_TILES=16, BKV=64, MinBlocksPerSm=1, WARPS=8> (BQ=128)
        // and fusedGQAPrefillMmaDim512Kernel<..., SameKV=false, BKV=32, MinBlocksPerSm=1, WARPS=8> (BQ=64)
        // including partial tail tiles (576 % 128 = 64; 576 % 64 = 0, plus 544 % 64 = 32).
        runDirectSameDtype(DataType.HALF, 1, 576, 640, 4, 2, 256, true, 2.0e-2, 4751L, "half_d256_8w_causal");
        runDirectSameDtype(DataType.BFLOAT16, 1, 576, 640, 4, 2, 256, true, 4.5e-2, 4752L, "bf16_d256_8w_causal");
        runDirectSameDtype(DataType.HALF, 1, 544, 608, 4, 2, 512, true, 2.0e-2, 4753L, "half_d512_8w_causal");
        runDirectSameDtype(DataType.BFLOAT16, 1, 544, 608, 4, 2, 512, true, 4.5e-2, 4754L, "bf16_d512_8w_causal");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Pure BFLOAT16 Multi-Q Split-KV Tensor Core decode seqQ=1 & seqQ=5 D=256 (Qwen3.8 exact verify & draft)")
    public void pureBf16MultiQSplitDecodeDim256(Nd4jBackend backend) {
        // Exercises fusedGQADecodeMultiQMmaSplitKernel across seqQ=1 (MTP draft/scalar, totalQ=6)
        // and seqQ=5 (MTP K=4 verify, totalQ=30) with long KV (2048 -> multi-split).
        runDirectSameDtype(DataType.BFLOAT16, 1, 1, 2048, 24, 4, 256, true, 4.0e-2, 4731L, "pure_bf16_d256_seq1_kv2048");
        runDirectSameDtype(DataType.BFLOAT16, 1, 5, 2048, 24, 4, 256, true, 4.0e-2, 4732L, "pure_bf16_d256_seq5_kv2048");
        runDirectSameDtype(DataType.BFLOAT16, 1, 5, 512, 24, 4, 256, false, 4.0e-2, 4733L, "pure_bf16_d256_seq5_noncausal");
        runDirectSameDtype(DataType.HALF, 1, 5, 2048, 24, 4, 128, true, 1.5e-2, 4734L, "pure_half_d128_seq5_kv2048");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Pure HALF/BFLOAT16 GQA Split-KV regQ decode G=2 D=256 (Gemma-4-31B SWA geometry)")
    public void pureHalfAndBf16GqaSplitDecodeG2Dim256(Nd4jBackend backend) {
        // Exercises specialized fusedGQADecodeGqaSplitKernel<T, KV, B, 2, 8, false> (32 Q heads, 16 KV heads, D=256).
        runDirectSameDtype(DataType.HALF, 1, 1, 2048, 32, 16, 256, true, 1.5e-2, 4741L, "pure_half_g2_d256_seq1_kv2048");
        runDirectSameDtype(DataType.BFLOAT16, 1, 1, 2048, 32, 16, 256, true, 4.0e-2, 4742L, "pure_bf16_g2_d256_seq1_kv2048");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("In-place windowed OnnxMultiHeadAttention chunked prefill with BFLOAT16 KV cache D=256")
    public void inPlaceBf16KvChunkedPrefillDim256(Nd4jBackend backend) {
        final int batch = 1;
        final int seqQ = 64;
        final int maxKv = 256;
        final int cachePos = 128;
        final int numQHeads = 24;
        final int numKvHeads = 4;
        final int headDim = 256;
        final double scale = 1.0 / Math.sqrt(headDim);

        Random rng = new Random(4721L);
        float[] qArr = randomFloats(rng, batch * seqQ * numQHeads * headDim, 0.25f);
        float[] curKArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.25f);
        float[] curVArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.25f);
        float[] pastKArr = randomFloats(rng, batch * numKvHeads * maxKv * headDim, 0.25f);
        float[] pastVArr = randomFloats(rng, batch * numKvHeads * maxKv * headDim, 0.25f);

        INDArray q = Nd4j.create(qArr, new long[]{batch, seqQ, numQHeads * headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray curK = Nd4j.create(curKArr, new long[]{batch, seqQ, numKvHeads * headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray curV = Nd4j.create(curVArr, new long[]{batch, seqQ, numKvHeads * headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray pastK = Nd4j.create(pastKArr, new long[]{batch, numKvHeads, maxKv, headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray pastV = Nd4j.create(pastVArr, new long[]{batch, numKvHeads, maxKv, headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray pos = Nd4j.createFromArray(new long[]{cachePos});

        float[] qQuant = q.castTo(DataType.FLOAT).data().asFloat();
        float[] curKQuant = curK.castTo(DataType.FLOAT).data().asFloat();
        float[] curVQuant = curV.castTo(DataType.FLOAT).data().asFloat();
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
                        refK[dstIdx] = curKQuant[srcIdx];
                        refV[dstIdx] = curVQuant[srcIdx];
                    }
                }
            }
        }
        double[] expected = referenceBshd(toDouble(qQuant), refK, refV, batch, seqQ, writtenKv,
                numQHeads, numKvHeads, headDim, scale, true, cachePos);

        INDArray[] outs = Nd4j.exec(new OnnxMultiHeadAttention(
                q, curK, curV, null, pastK, pastV, pos, numQHeads, scale, true));
        float[] actual = outs[0].castTo(DataType.FLOAT).data().asFloat();
        assertClose(expected, actual, 4.0e-2, "inPlaceBf16KvChunkedPrefillDim256");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("In-place windowed OnnxMultiHeadAttention chunked prefill with BFLOAT16 KV cache D=512 (Gemma-4 global)")
    public void inPlaceBf16KvChunkedPrefillDim512(Nd4jBackend backend) {
        final int batch = 1;
        final int seqQ = 64;
        final int maxKv = 256;
        final int cachePos = 128;
        final int numQHeads = 32;
        final int numKvHeads = 4;
        final int headDim = 512;
        final double scale = 1.0 / Math.sqrt(headDim);

        Random rng = new Random(4751L);
        float[] qArr = randomFloats(rng, batch * seqQ * numQHeads * headDim, 0.25f);
        float[] curKArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.25f);
        float[] curVArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.25f);
        float[] pastKArr = randomFloats(rng, batch * numKvHeads * maxKv * headDim, 0.25f);
        float[] pastVArr = randomFloats(rng, batch * numKvHeads * maxKv * headDim, 0.25f);

        INDArray q = Nd4j.create(qArr, new long[]{batch, seqQ, numQHeads * headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray curK = Nd4j.create(curKArr, new long[]{batch, seqQ, numKvHeads * headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray curV = Nd4j.create(curVArr, new long[]{batch, seqQ, numKvHeads * headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray pastK = Nd4j.create(pastKArr, new long[]{batch, numKvHeads, maxKv, headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray pastV = Nd4j.create(pastVArr, new long[]{batch, numKvHeads, maxKv, headDim}, DataType.FLOAT)
                .castTo(DataType.BFLOAT16);
        INDArray pos = Nd4j.createFromArray(new long[]{cachePos});

        float[] qQuant = q.castTo(DataType.FLOAT).data().asFloat();
        float[] curKQuant = curK.castTo(DataType.FLOAT).data().asFloat();
        float[] curVQuant = curV.castTo(DataType.FLOAT).data().asFloat();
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
                        refK[dstIdx] = curKQuant[srcIdx];
                        refV[dstIdx] = curVQuant[srcIdx];
                    }
                }
            }
        }
        double[] expected = referenceBshd(toDouble(qQuant), refK, refV, batch, seqQ, writtenKv,
                numQHeads, numKvHeads, headDim, scale, true, cachePos);

        INDArray[] outs = Nd4j.exec(new OnnxMultiHeadAttention(
                q, curK, curV, null, pastK, pastV, pos, numQHeads, scale, true));
        float[] actual = outs[0].castTo(DataType.FLOAT).data().asFloat();
        assertClose(expected, actual, 4.0e-2, "inPlaceBf16KvChunkedPrefillDim512");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Quantized FP8 E4M3 & INT8 KV Tensor Core MMA chunked prefill (D=64, 128, 256)")
    public void quantizedFp8AndInt8PrefillMmaParity(Nd4jBackend backend) {
        runQuantizedPrefillMma(DataType.BFLOAT16, KVCacheQuantize.FORMAT_FP8_E4M3, 1, 64, 192, 128, 8, 2, 64, 2.5e-2, 4801L, "bf16_fp8e4m3_d64");
        runQuantizedPrefillMma(DataType.BFLOAT16, KVCacheQuantize.FORMAT_FP8_E4M3, 1, 64, 192, 128, 8, 2, 128, 2.5e-2, 4802L, "bf16_fp8e4m3_d128");
        runQuantizedPrefillMma(DataType.BFLOAT16, KVCacheQuantize.FORMAT_FP8_E4M3, 1, 64, 192, 128, 8, 2, 256, 2.5e-2, 4803L, "bf16_fp8e4m3_d256");
        runQuantizedPrefillMma(DataType.HALF, KVCacheQuantize.FORMAT_FP8_E4M3, 1, 64, 192, 128, 8, 2, 128, 1.0e-2, 4804L, "half_fp8e4m3_d128");
        runQuantizedPrefillMma(DataType.FLOAT, KVCacheQuantize.FORMAT_INT8, 1, 64, 192, 128, 8, 2, 128, 1.0e-2, 4805L, "f32_int8_d128");
    }

    private void runQuantizedPrefillMma(DataType dtype, int kvFormat, int batch, int seqQ, int maxKv, int cachePos,
                                        int numQHeads, int numKvHeads, int headDim, double tol, long seed, String label) {
        double scale = 1.0 / Math.sqrt(headDim);
        Random rng = new Random(seed);
        float[] qArr = randomFloats(rng, batch * seqQ * numQHeads * headDim, 0.25f);
        float[] curKArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.25f);
        float[] curVArr = randomFloats(rng, batch * seqQ * numKvHeads * headDim, 0.25f);
        float[] histKArr = randomFloats(rng, batch * maxKv * numKvHeads * headDim, 0.25f);
        float[] histVArr = randomFloats(rng, batch * maxKv * numKvHeads * headDim, 0.25f);

        INDArray q = Nd4j.create(qArr, new long[]{batch, seqQ, numQHeads, headDim}, DataType.FLOAT).castTo(dtype);
        INDArray curK = Nd4j.create(curKArr, new long[]{batch, seqQ, numKvHeads, headDim}, DataType.FLOAT).castTo(dtype);
        INDArray curV = Nd4j.create(curVArr, new long[]{batch, seqQ, numKvHeads, headDim}, DataType.FLOAT).castTo(dtype);
        INDArray histK = Nd4j.create(histKArr, new long[]{batch, maxKv, numKvHeads, headDim}, DataType.FLOAT);
        INDArray histV = Nd4j.create(histVArr, new long[]{batch, maxKv, numKvHeads, headDim}, DataType.FLOAT);

        INDArray keyCache = Nd4j.exec(new KVCacheQuantize(histK, kvFormat, true))[0];
        INDArray valCache = Nd4j.exec(new KVCacheQuantize(histV, kvFormat, true))[0];
        INDArray[] sepK = Nd4j.exec(new KVCacheQuantize(histK, kvFormat));
        INDArray[] sepV = Nd4j.exec(new KVCacheQuantize(histV, kvFormat));
        INDArray deqHistK = Nd4j.exec(new KVCacheDequantize(sepK[0], sepK[1], kvFormat, headDim))[0];
        INDArray deqHistV = Nd4j.exec(new KVCacheDequantize(sepV[0], sepV[1], kvFormat, headDim))[0];

        float[] qQuant = q.castTo(DataType.FLOAT).data().asFloat();
        float[] curKQuant = curK.castTo(DataType.FLOAT).data().asFloat();
        float[] curVQuant = curV.castTo(DataType.FLOAT).data().asFloat();
        float[] deqKFloats = deqHistK.castTo(DataType.FLOAT).data().asFloat();
        float[] deqVFloats = deqHistV.castTo(DataType.FLOAT).data().asFloat();
        int writtenKv = cachePos + seqQ;
        double[] refK = new double[batch * writtenKv * numKvHeads * headDim];
        double[] refV = new double[batch * writtenKv * numKvHeads * headDim];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < cachePos; t++) {
                for (int h = 0; h < numKvHeads; h++) {
                    for (int d = 0; d < headDim; d++) {
                        int srcIdx = ((b * maxKv + t) * numKvHeads + h) * headDim + d;
                        int dstIdx = ((b * writtenKv + t) * numKvHeads + h) * headDim + d;
                        refK[dstIdx] = deqKFloats[srcIdx];
                        refV[dstIdx] = deqVFloats[srcIdx];
                    }
                }
            }
            for (int t = 0; t < seqQ; t++) {
                for (int h = 0; h < numKvHeads; h++) {
                    for (int d = 0; d < headDim; d++) {
                        int srcIdx = ((b * seqQ + t) * numKvHeads + h) * headDim + d;
                        int dstIdx = ((b * writtenKv + (cachePos + t)) * numKvHeads + h) * headDim + d;
                        refK[dstIdx] = curKQuant[srcIdx];
                        refV[dstIdx] = curVQuant[srcIdx];
                    }
                }
            }
        }
        double[] expected = referenceBshd(toDouble(qQuant), refK, refV, batch, seqQ, writtenKv,
                numQHeads, numKvHeads, headDim, scale, true, cachePos);

        INDArray empty = Nd4j.empty(dtype);
        INDArray pos = Nd4j.scalar(DataType.INT64, cachePos);
        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(q, curV, curK, empty, empty, keyCache, valCache, pos, empty)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(true, false, true)
                .addIntegerArguments(0, kvFormat)
                .build();
        INDArray[] outs = Nd4j.exec(op);
        Nd4j.getExecutioner().commit();
        float[] actual = outs[0].castTo(DataType.FLOAT).data().asFloat();
        assertClose(expected, actual, tol, label);
    }

    private void runDirectSameDtype(DataType dtype, int batch, int seqQ, int seqKV,
                                    int numQHeads, int numKvHeads, int headDim,
                                    boolean causal, double tol, long seed, String label) {
        double scale = 1.0 / Math.sqrt(headDim);
        Random rng = new Random(seed);
        float[] qData = randomFloats(rng, batch * seqQ * numQHeads * headDim, 0.25f);
        float[] kData = randomFloats(rng, batch * seqKV * numKvHeads * headDim, 0.25f);
        float[] vData = randomFloats(rng, batch * seqKV * numKvHeads * headDim, 0.25f);

        INDArray q = Nd4j.create(qData, new long[]{batch, seqQ, numQHeads, headDim}, DataType.FLOAT).castTo(dtype);
        INDArray k = Nd4j.create(kData, new long[]{batch, seqKV, numKvHeads, headDim}, DataType.FLOAT).castTo(dtype);
        INDArray v = Nd4j.create(vData, new long[]{batch, seqKV, numKvHeads, headDim}, DataType.FLOAT).castTo(dtype);
        INDArray out = Nd4j.create(dtype, batch, seqQ, numQHeads, headDim);

        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(q, v, k)
                .addOutputs(out)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(causal)
                .build();
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.setInputArrays(q, v, k);
            ctx.setOutputArrays(out);
            ctx.setTArguments(scale, 0.0);
            ctx.setBArguments(causal);
            ctx.shapeFunctionOverride(true);
            Nd4j.getExecutioner().exec(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException(e);
        }

        double[] qQuant = toDouble(q.castTo(DataType.FLOAT).data().asFloat());
        double[] kQuant = toDouble(k.castTo(DataType.FLOAT).data().asFloat());
        double[] vQuant = toDouble(v.castTo(DataType.FLOAT).data().asFloat());
        int qOffset = Math.max(0, seqKV - seqQ);
        double[] expected = referenceBshd(qQuant, kQuant, vQuant, batch, seqQ, seqKV,
                numQHeads, numKvHeads, headDim, scale, causal, qOffset);
        assertClose(expected, out.castTo(DataType.FLOAT).data().asFloat(), tol, label);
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

        // dot_product_attention_v2 input order: (query, value, key).
        // Use OpContext with shapeFunctionOverride(true) and a single output so
        // DeclarableOp::prepareOutputs does NOT allocate quadratic [B, H, seqQ, seqKV]
        // attentionScores/attentionLogits buffers — forcing the output-only FlashAttention
        // MMA / split-K decode path (fusedGQAPrefillMmaKernel / fusedGQADecodeCuda) with
        // zero-cast HALF/BFLOAT16 KV reads.
        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(q, v, k)
                .addOutputs(out)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(causal)
                .build();
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.setInputArrays(q, v, k);
            ctx.setOutputArrays(out);
            ctx.setTArguments(scale, 0.0);
            ctx.setBArguments(causal);
            ctx.shapeFunctionOverride(true);
            Nd4j.getExecutioner().exec(op, ctx);
        } catch (Exception e) {
            throw new RuntimeException(e);
        }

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

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Benchmark LFM2.5 SameDiff DSP REPLAYING chunked prefill: MMA+HALF KV vs SIMT+HALF KV vs SIMT+FP32 KV")
    public void benchmarkLfm25PrefillMmaVsSimt(Nd4jBackend backend) {
        Assumptions.assumeTrue(Boolean.getBoolean("dl4j.bench.flashAttention"),
                "Enable with -Ddl4j.bench.flashAttention=true");
        Assumptions.assumeTrue(Nd4j.backends().isCudaAvailable(), "requires CUDA");

        final int chunkLen = Integer.getInteger("dl4j.bench.chunkLen", 2048);
        final int numChunks = Integer.getInteger("dl4j.bench.chunks", 25); // 25 * 2048 = 51,200 tokens
        final int maxKvLen = chunkLen * (numChunks + 1);
        final int numQHeads = 32;
        final int numKvHeads = 8;
        final int headDim = 64;

        var environment = Nd4j.getEnvironment();
        boolean prevTf32 = environment.cublasTf32Enabled();
        boolean dynamicPlans = InferenceSession.isDynamicShapePlanEnabled();
        boolean sectionFusion = environment.tritonSectionFusion();
        boolean graphCapture = environment.tritonGraphCapture();
        boolean compileAll = environment.tritonCompileAll();
        boolean consolidatedArgs = environment.tritonConsolidatedArgTable();
        boolean dirtyTracking = environment.tritonArgDirtyTracking();
        boolean mergeSegments = environment.dspFreezeMergeSegments();
        int captureMinExec = environment.tritonCaptureMinExec();
        String forceRecompile = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
        System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "true");

        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            environment.setTritonSectionFusion(true);
            environment.setTritonGraphCapture(true);
            environment.setTritonCompileAll(true);
            environment.setTritonConsolidatedArgTable(true);
            environment.setTritonArgDirtyTracking(true);
            environment.setDspFreezeMergeSegments(true);
            environment.setTritonCaptureMinExec(1);

            environment.setCublasTf32Enabled(true);
            double[] mmaHalfMs = runDspReplayChunkedPrefillBench(
                    DataType.HALF, chunkLen, maxKvLen, numChunks, numQHeads, numKvHeads, headDim, "MMA+HALF_KV");

            environment.setCublasTf32Enabled(false);
            double[] simtHalfMs = runDspReplayChunkedPrefillBench(
                    DataType.HALF, chunkLen, maxKvLen, numChunks, numQHeads, numKvHeads, headDim, "SIMT+HALF_KV");

            environment.setCublasTf32Enabled(false);
            double[] simtF32Ms = runDspReplayChunkedPrefillBench(
                    DataType.FLOAT, chunkLen, maxKvLen, numChunks, numQHeads, numKvHeads, headDim, "SIMT+FP32_KV");

            System.out.println("=== LFM2.5 SameDiff DSP REPLAYING Chunked Prefill Benchmark "
                    + "(B=1, chunk=" + chunkLen + ", Hq=32, Hkv=8, D=64, causal=true, CUDA_GRAPHS) ===");
            System.out.println(String.format("%-6s | %-8s | %12s | %12s | %12s | %9s | %10s",
                    "chunk", "seqKV", "SIMT+F32(ms)", "SIMT+F16(ms)", "MMA+F16(ms)", "Speedup", "MMA TFLOP/s"));
            double totalSimtF32 = 0.0;
            double totalSimtF16 = 0.0;
            double totalMmaF16 = 0.0;
            // Steps 0 (warmup) & 1 (CUDA graph capture) excluded from steady-state replay totals.
            for (int step = 2; step < numChunks; step++) {
                long seqKV = (long) (step + 1) * chunkLen;
                double avgKv = seqKV - 0.5 * chunkLen;
                double flops = 4.0 * numQHeads * chunkLen * avgKv * headDim;
                double tflops = (flops / (mmaHalfMs[step] * 1e-3)) / 1e12;
                double speedup = simtF32Ms[step] / mmaHalfMs[step];
                totalSimtF32 += simtF32Ms[step];
                totalSimtF16 += simtHalfMs[step];
                totalMmaF16 += mmaHalfMs[step];
                if (step == 2 || step == 3 || step == 7 || step == 15 || step == numChunks - 1) {
                    System.out.println(String.format("%-6d | %-8d | %12.3f | %12.3f | %12.3f | %8.2fx | %10.2f",
                            step, seqKV, simtF32Ms[step], simtHalfMs[step], mmaHalfMs[step], speedup, tflops));
                }
            }
            System.out.println(String.format("TOTAL (chunks 2..%d): SIMT+F32=%.1f ms | SIMT+F16=%.1f ms | MMA+F16=%.1f ms | Speedup=%.2fx",
                    numChunks - 1, totalSimtF32, totalSimtF16, totalMmaF16, totalSimtF32 / totalMmaF16));
            System.out.flush();
        } finally {
            environment.setCublasTf32Enabled(prevTf32);
            environment.setTritonCaptureMinExec(captureMinExec);
            environment.setDspFreezeMergeSegments(mergeSegments);
            environment.setTritonArgDirtyTracking(dirtyTracking);
            environment.setTritonConsolidatedArgTable(consolidatedArgs);
            environment.setTritonCompileAll(compileAll);
            environment.setTritonGraphCapture(graphCapture);
            environment.setTritonSectionFusion(sectionFusion);
            InferenceSession.setDynamicShapePlanEnabled(dynamicPlans);
            if (forceRecompile == null) {
                System.clearProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);
            } else {
                System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, forceRecompile);
            }
        }
    }

    private static double[] runDspReplayChunkedPrefillBench(
            DataType kvCacheType, int chunkLen, int maxKvLen, int numChunks,
            int numQHeads, int numKvHeads, int headDim, String label) {
        double[] chunkMs = new double[numChunks];
        try (SameDiff sd = SameDiff.create();
             INDArray query = Nd4j.rand(DataType.FLOAT, 1, chunkLen, numQHeads, headDim).muli(0.25f);
             INDArray key = Nd4j.rand(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim).muli(0.25f);
             INDArray value = Nd4j.rand(DataType.FLOAT, 1, chunkLen, numKvHeads, headDim).muli(0.25f);
             INDArray position = Nd4j.scalar(DataType.LONG, 0L);
             INDArray keyCache = Nd4j.zeros(kvCacheType, 1, maxKvLen, numKvHeads, headDim);
             INDArray valueCache = Nd4j.zeros(kvCacheType, 1, maxKvLen, numKvHeads, headDim)) {
            SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, chunkLen, numQHeads, headDim);
            SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, chunkLen, numKvHeads, headDim);
            SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, chunkLen, numKvHeads, headDim);
            SDVariable keys = sd.placeHolder("keys", kvCacheType, 1, maxKvLen, numKvHeads, headDim);
            SDVariable values = sd.placeHolder("values", kvCacheType, 1, maxKvLen, numKvHeads, headDim);
            SDVariable pos = sd.placeHolder("position", DataType.LONG);
            SDVariable scaledQ = q.mul("scaled_q", 1.0f);
            SDVariable attn = sd.nn.dotProductAttentionV2("attn", scaledQ, v, k, null, null,
                    keys, values, pos, null, 0.0, 0.0, true, false);
            attn.mul("out", 1.0f);

            sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.compileDynamicShapePlan("out");
            sd.compileNativeDynamicShapePlan("out");

            Map<String, INDArray> feeds = new HashMap<>(Map.of(
                    "q", query, "k", key, "v", value,
                    "keys", keyCache, "values", valueCache,
                    "position", position));

            for (int step = 0; step < numChunks; step++) {
                long chunkOffset = (long) step * chunkLen;
                position.assign(chunkOffset);
                position.syncToDevice();
                Nd4j.getExecutioner().commit();
                long t0 = System.nanoTime();
                Map<String, INDArray> out = sd.output(feeds, "out");
                Nd4j.getExecutioner().commit();
                long t1 = System.nanoTime();
                chunkMs[step] = (t1 - t0) / 1e6;
                try {
                    if (step == 0 || step == 2 || step == numChunks - 1) {
                        INDArray arr = out.get("out");
                        float first = arr.getFloat(0, 0, 0, 0);
                        float last = arr.getFloat(0, chunkLen - 1, numQHeads - 1, headDim - 1);
                        assertFalse(Float.isNaN(first) || Float.isInfinite(first)
                                || Float.isNaN(last) || Float.isInfinite(last),
                                label + ": non-finite output at step=" + step);
                    }
                } finally {
                    out.values().forEach(INDArray::close);
                }
            }
            DspPlanAssertions.assertNoCaptureFailures(sd, label + " capture");
            DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, Math.max(1, numChunks - 2),
                    label + " must reach steady-state CUDA graph replay");
            DspPlanAssertions.assertFullyReplaying(sd, label + " must stay REPLAYING");
        }
        return chunkMs;
    }
}
