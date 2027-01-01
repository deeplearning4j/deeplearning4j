/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DsaLightningIndexer;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Exact parity and long-context throughput verification for packed-INT8 {@link DsaLightningIndexer}
 * with exact pigeonhole BlockAmax-Skip pruning (arXiv:2612.50314) and multi-CTA INT8 Split-KV.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
@DisplayName("DSA Lightning Indexer INT8 BlockAmax-Skip + Split-KV Tests")
public class DsaLightningIndexerBlockAmaxSkipTest {

    private static final float MASK_FILL = -1.0e9f;

    /**
     * Exact Java reference matching the packed-INT8 DSA Lightning Indexer contract:
     * {@code s(k) = cm_k + sum_h w_h * max(0, kScale_k * dot(Q_h, q_k))}.
     */
    private static float[] referenceInt8DsaMask(
            float[] qData, byte[] packedK, float[] wData, float[] maskData,
            int B, int Tq, int Hidx, int Didx, int Tk, int topK, float wScale, float maskFill) {
        final int packedRowBytes = Didx + 4;
        ByteBuffer bb = ByteBuffer.wrap(packedK).order(ByteOrder.LITTLE_ENDIAN);
        float[] out = new float[B * Tq * Tk];
        float[] scores = new float[Tk];

        for (int b = 0; b < B; b++) {
            for (int qi = 0; qi < Tq; qi++) {
                int mBase = (b * Tq + qi) * Tk;
                int validCount = 0;
                for (int ki = 0; ki < Tk; ki++) {
                    float cm = maskData[mBase + ki];
                    if (cm <= -1.0e4f) {
                        scores[ki] = maskFill;
                        continue;
                    }
                    int rowOff = (b * Tk + ki) * packedRowBytes;
                    float kScale = bb.getFloat(rowOff + Didx);
                    float s = cm;
                    for (int h = 0; h < Hidx; h++) {
                        float wh = wData[(b * Tq + qi) * Hidx + h] * wScale;
                        float dot = 0.0f;
                        int qOff = ((b * Tq + qi) * Hidx + h) * Didx;
                        for (int d = 0; d < Didx; d++) {
                            dot += qData[qOff + d] * packedK[rowOff + d];
                        }
                        dot *= kScale;
                        if (dot > 0.0f) {
                            s += wh * dot;
                        }
                    }
                    scores[ki] = s;
                    validCount++;
                }

                if (topK <= 0) {
                    System.arraycopy(maskData, mBase, out, mBase, Tk);
                } else if (validCount <= topK) {
                    for (int ki = 0; ki < Tk; ki++) {
                        float cm = maskData[mBase + ki];
                        out[mBase + ki] = (cm > -1.0e4f) ? cm : maskFill;
                    }
                } else {
                    float[] valid = new float[validCount];
                    int idx = 0;
                    for (int ki = 0; ki < Tk; ki++) {
                        if (maskData[mBase + ki] > -1.0e4f) {
                            valid[idx++] = scores[ki];
                        }
                    }
                    Arrays.sort(valid);
                    float kth = valid[validCount - topK];
                    for (int ki = 0; ki < Tk; ki++) {
                        float cm = maskData[mBase + ki];
                        out[mBase + ki] = (cm > -1.0e4f && scores[ki] >= kth) ? cm : maskFill;
                    }
                }
            }
        }
        return out;
    }

    private static void packFloatRowToInt8(float[] src, int srcOff, byte[] dst, int rowByteOff, int Didx) {
        float absMax = 0.0f;
        for (int d = 0; d < Didx; d++) {
            float a = Math.abs(src[srcOff + d]);
            if (a > absMax) absMax = a;
        }
        float scale = absMax > 0.0f ? absMax / 127.0f : 0.0f;
        float invScale = absMax > 0.0f ? 127.0f / absMax : 0.0f;
        for (int d = 0; d < Didx; d++) {
            int q = (int) Math.max(-127.0, Math.min(127.0, Math.rint(src[srcOff + d] * invScale)));
            dst[rowByteOff + d] = (byte) q;
        }
        ByteBuffer.wrap(dst, rowByteOff + Didx, 4).order(ByteOrder.LITTLE_ENDIAN).putFloat(scale);
    }

    /**
     * Builds a realistic heavy-tailed LLM KV key table:
     * <ul>
     *   <li>Attention sinks [0..16), recent tail [activeEnd - 2*topK .. activeEnd), and ~5% mid-context
     *       salient outlier keys have higher scale and query alignment (realistic sparse-attention hotspots).</li>
     *   <li>The remaining ~80% background keys have lower scale (0.04x-0.12x), making them provably prunable
     *       under the exact pigeonhole BlockAmax-Skip upper bound.</li>
     * </ul>
     */
    private static void populateKeyTable(
            float[] qRef, float[] pastK, float[] kNew,
            int B, int Tq, int Hidx, int Didx, int Tk, int cachePos, int topK,
            boolean heavyTail, boolean includeMidSpike, boolean includeZeroRows, Random rng) {
        for (int b = 0; b < B; b++) {
            int activeEnd = Math.min(Tk, cachePos + Tq);
            int tailBegin = Math.max(0, activeEnd - Math.max(2 * topK, 128));
            for (int ki = 0; ki < Tk; ki++) {
                int kOff = (b * Tk + ki) * Didx;
                if (includeZeroRows && (ki == 17 || ki == 103)) {
                    Arrays.fill(pastK, kOff, kOff + Didx, 0.0f);
                    continue;
                }
                boolean isSink = ki < 16;
                boolean isTail = ki >= tailBegin && ki < activeEnd;
                boolean isSalient = heavyTail && ((ki % 23) == 5);
                boolean isMidSpike = includeMidSpike && (ki == Math.min(500, Math.max(20, tailBegin / 2)));

                float amp;
                if (isMidSpike) {
                    amp = 8.0f;
                } else if (!heavyTail) {
                    amp = 1.0f;
                } else if (isSink || isTail) {
                    amp = 2.0f + rng.nextFloat() * 1.5f;
                } else if (isSalient) {
                    amp = 1.5f + rng.nextFloat() * 1.5f;
                } else {
                    amp = 0.04f + rng.nextFloat() * 0.08f;
                }

                for (int d = 0; d < Didx; d++) {
                    float base = (rng.nextFloat() - 0.5f) * 2.0f;
                    if (isMidSpike || (heavyTail && (isTail || isSink || isSalient))) {
                        // Align positively with query head 0 so tail/sink/salient keys have realistic high ReLU dots
                        float q0 = qRef[(b * Tq) * Hidx * Didx + d];
                        base = 0.65f * q0 + 0.35f * base;
                    }
                    pastK[kOff + d] = base * amp;
                }
            }
            for (int qi = 0; qi < Tq; qi++) {
                int nOff = (b * Tq + qi) * Didx;
                for (int d = 0; d < Didx; d++) {
                    float q0 = qRef[(b * Tq + qi) * Hidx * Didx + d];
                    kNew[nOff + d] = (0.7f * q0 + 0.3f * (rng.nextFloat() - 0.5f) * 2.0f) * 2.5f;
                }
            }
        }
    }

    private static void verifyExactInt8Parity(
            String label, int B, int Tq, int Hidx, int Didx, int Tk, int cachePos, int topK,
            float wScale, DataType qType, DataType cacheType,
            boolean heavyTail, boolean mixedSignWeights, boolean includeMidSpike,
            boolean includeZeroRows, boolean forceTies, long seed) {
        Random rng = new Random(seed);
        float[] qData = new float[B * Tq * Hidx * Didx];
        float[] wData = new float[B * Tq * Hidx];
        float[] pastK = new float[B * Tk * Didx];
        float[] kNew = new float[B * Tq * Didx];
        float[] maskData = new float[B * Tq * Tk];

        for (int i = 0; i < qData.length; i++) {
            qData[i] = (rng.nextFloat() - 0.5f) * 2.0f;
        }
        for (int i = 0; i < wData.length; i++) {
            wData[i] = mixedSignWeights
                    ? ((i % 3 == 0) ? -(0.1f + rng.nextFloat() * 0.5f) : (0.2f + rng.nextFloat()))
                    : (0.2f + rng.nextFloat());
        }

        // Round Q to qType so reference and native see identical quantized query values
        INDArray idxQ = Nd4j.create(qData, new long[]{B, Tq, Hidx, Didx}, DataType.FLOAT).castTo(qType);
        float[] qExact = idxQ.castTo(DataType.FLOAT).reshape(B * Tq * Hidx * Didx).toFloatVector();

        populateKeyTable(qExact, pastK, kNew, B, Tq, Hidx, Didx, Tk, cachePos, topK,
                heavyTail, includeMidSpike, includeZeroRows, rng);

        if (forceTies && Tk >= 256) {
            // Duplicate a salient row across 16 keys to force exact score ties right at the topK boundary
            for (int b = 0; b < B; b++) {
                int srcOff = (b * Tk + Math.max(0, cachePos - 10)) * Didx;
                for (int j = 0; j < 16; j++) {
                    int dstKi = 40 + j * 7;
                    if (dstKi < cachePos) {
                        System.arraycopy(pastK, srcOff, pastK, (b * Tk + dstKi) * Didx, Didx);
                    }
                }
            }
        }

        for (int b = 0; b < B; b++) {
            for (int qi = 0; qi < Tq; qi++) {
                int activeLimit = cachePos + qi;
                for (int ki = 0; ki < Tk; ki++) {
                    maskData[(b * Tq + qi) * Tk + ki] = (ki <= activeLimit) ? 0.0f : MASK_FILL;
                }
            }
        }

        int packedRowBytes = Didx + 4;
        byte[] packedPast = new byte[B * Tk * packedRowBytes];
        byte[] packedExpected = new byte[B * Tk * packedRowBytes];
        for (int b = 0; b < B; b++) {
            for (int ki = 0; ki < Tk; ki++) {
                int rowOff = (b * Tk + ki) * packedRowBytes;
                packFloatRowToInt8(pastK, (b * Tk + ki) * Didx, packedPast, rowOff, Didx);
                if (ki >= cachePos && ki < cachePos + Tq) {
                    packFloatRowToInt8(kNew, (b * Tq + (ki - cachePos)) * Didx, packedExpected, rowOff, Didx);
                } else {
                    System.arraycopy(packedPast, rowOff, packedExpected, rowOff, packedRowBytes);
                }
            }
        }

        float[] expectedMask = referenceInt8DsaMask(
                qExact, packedExpected, wData, maskData, B, Tq, Hidx, Didx, Tk, topK, wScale, MASK_FILL);

        INDArray idxK = Nd4j.create(kNew, new long[]{B, Tq, Didx}, DataType.FLOAT);
        INDArray idxW = Nd4j.create(wData, new long[]{B, Tq, Hidx}, DataType.FLOAT);
        INDArray pastInt8 = Nd4j.create(packedPast, new long[]{B, Tk, packedRowBytes}, cacheType);
        INDArray causalMask = Nd4j.create(maskData, new long[]{B, 1, Tq, Tk}, DataType.FLOAT);
        INDArray cachePosArr = Nd4j.scalar(DataType.INT64, cachePos);

        INDArray[] outs = Nd4j.exec(new DsaLightningIndexer(
                idxQ, idxK, idxW, pastInt8, causalMask, cachePosArr, topK, wScale, MASK_FILL));
        float[] actualMask = outs[1].reshape(B * Tq * Tk).toFloatVector();

        int mismatches = 0;
        int firstMismatch = -1;
        for (int i = 0; i < expectedMask.length; i++) {
            boolean expKeep = expectedMask[i] > -1.0e4f;
            boolean actKeep = actualMask[i] > -1.0e4f;
            if (expKeep != actKeep || Math.abs(expectedMask[i] - actualMask[i]) > 1e-4f) {
                if (firstMismatch < 0) firstMismatch = i;
                mismatches++;
            }
        }
        assertEquals(0, mismatches,
                String.format("%s: exact INT8 DSA mask parity failed (mismatches=%d firstIdx=%d exp=%f act=%f)",
                        label, mismatches, firstMismatch,
                        firstMismatch >= 0 ? expectedMask[firstMismatch] : 0.0f,
                        firstMismatch >= 0 ? actualMask[firstMismatch] : 0.0f));

        idxQ.close();
        idxK.close();
        idxW.close();
        pastInt8.close();
        causalMask.close();
        cachePosArr.close();
        outs[0].close();
        outs[1].close();
    }

    @Test
    @DisplayName("Exact BlockAmax-Skip + Multi-CTA INT8 Split-KV parity (long-context & adversarial)")
    void testExactBlockAmaxSkipParityLongContextAndAdversarial() {
        // 1. Long-context heavy-tailed decode (exercises Multi-CTA INT8 Split-KV + BlockAmax-Skip)
        verifyExactInt8Parity("long_heavy_4096_f32", 1, 1, 16, 128, 4096, 4000, 64,
                0.25f, DataType.FLOAT, DataType.INT8, true, false, true, true, false, 1001L);

        // 2. Multi-batch multi-query Split-KV with BF16 queries and UINT8 cache
        verifyExactInt8Parity("multi_bq_2048_bf16_u8", 2, 3, 8, 64, 2048, 1900, 32,
                0.5f, DataType.BFLOAT16, DataType.UINT8, true, false, true, false, false, 1002L);

        // 3. Single-CTA BlockAmax-Skip path (Tk < 2048)
        verifyExactInt8Parity("single_cta_1024", 1, 2, 16, 128, 1024, 960, 64,
                0.25f, DataType.FLOAT, DataType.INT8, true, false, true, true, false, 1003L);

        // 4. Adversarial uniform scales (0% prunable)
        verifyExactInt8Parity("adversarial_uniform_2048", 1, 1, 16, 128, 2048, 2000, 64,
                0.25f, DataType.FLOAT, DataType.INT8, false, false, false, false, false, 1004L);

        // 5. Adversarial mixed positive & negative router weights w_h
        verifyExactInt8Parity("adversarial_mixed_sign_w", 1, 2, 16, 64, 2048, 1980, 64,
                0.3f, DataType.FLOAT, DataType.INT8, true, true, true, false, false, 1005L);

        // 6. Adversarial exact ties at topK boundary
        verifyExactInt8Parity("adversarial_exact_ties", 1, 1, 8, 64, 2048, 1950, 32,
                0.25f, DataType.FLOAT, DataType.INT8, true, false, false, false, true, 1006L);

        // 7. Non-multiple-of-4 Didx (char4 alignment fallback guard)
        verifyExactInt8Parity("unaligned_didx_30", 1, 1, 8, 30, 2048, 1900, 32,
                0.25f, DataType.FLOAT, DataType.INT8, true, false, true, false, false, 1007L);

        // 8. Early exit: validCount <= topK
        verifyExactInt8Parity("early_exit_valid_le_topk", 1, 2, 8, 64, 2048, 24, 64,
                0.25f, DataType.FLOAT, DataType.INT8, true, false, false, false, false, 1008L);
    }

    @Test
    @DisplayName("Long-context packed-INT8 DSA Lightning Indexer A/B latency microbenchmark")
    void testLongContextInt8DsaBenchmark() {
        final String backendName = Nd4j.getBackend().getClass().getSimpleName();
        final boolean isCuda = backendName.toLowerCase().contains("cuda")
                || backendName.toLowerCase().contains("cublas");
        final int B = 1;
        final int Tq = 1;
        final int Hidx = 32;
        final int Didx = 128;
        final int topK = 128;
        final float wScale = 0.25f;
        final int packedRowBytes = Didx + 4;
        final int warmupIters = isCuda ? 15 : 4;
        final int benchIters = isCuda ? 40 : 6;
        final int trials = isCuda ? 5 : 3;

        int[][] configs = {
            // {Tk, heavyTail (1=heavy ~80% prunable, 0=uniform 0% prunable)}
            {4096, 1},
            {16384, 1},
            {32768, 1},
            {16384, 0}
        };

        for (int[] cfg : configs) {
            final int Tk = cfg[0];
            final boolean heavyTail = cfg[1] == 1;
            final int cachePos = Tk - 1;
            final String dist = heavyTail ? "heavy_80pct_prunable" : "uniform_0pct_prunable";

            Random rng = new Random(77001L + Tk + (heavyTail ? 1 : 0));
            float[] qData = new float[B * Tq * Hidx * Didx];
            float[] wData = new float[B * Tq * Hidx];
            float[] pastK = new float[B * Tk * Didx];
            float[] kNew = new float[B * Tq * Didx];
            float[] maskData = new float[B * Tq * Tk];

            for (int i = 0; i < qData.length; i++) qData[i] = (rng.nextFloat() - 0.5f) * 2.0f;
            for (int i = 0; i < wData.length; i++) wData[i] = 0.2f + rng.nextFloat();
            populateKeyTable(qData, pastK, kNew, B, Tq, Hidx, Didx, Tk, cachePos, topK,
                    heavyTail, false, false, rng);
            Arrays.fill(maskData, 0.0f);

            byte[] packedPast = new byte[B * Tk * packedRowBytes];
            for (int ki = 0; ki < Tk; ki++) {
                packFloatRowToInt8(pastK, ki * Didx, packedPast, ki * packedRowBytes, Didx);
            }

            INDArray idxQ = Nd4j.create(qData, new long[]{B, Tq, Hidx, Didx}, DataType.FLOAT);
            INDArray idxK = Nd4j.create(kNew, new long[]{B, Tq, Didx}, DataType.FLOAT);
            INDArray idxW = Nd4j.create(wData, new long[]{B, Tq, Hidx}, DataType.FLOAT);
            INDArray pastInt8 = Nd4j.create(packedPast, new long[]{B, Tk, packedRowBytes}, DataType.INT8);
            INDArray causalMask = Nd4j.create(maskData, new long[]{B, 1, Tq, Tk}, DataType.FLOAT);
            INDArray cachePosArr = Nd4j.scalar(DataType.INT64, cachePos);
            INDArray effMask = Nd4j.create(DataType.FLOAT, B, 1, Tq, Tk);

            DynamicCustomOp op = DynamicCustomOp.builder("dsa_lightning_indexer")
                    .addInputs(idxQ, idxK, idxW, pastInt8, causalMask, cachePosArr)
                    .addOutputs(pastInt8, effMask)
                    .addIntegerArguments(topK)
                    .addFloatingPointArguments((double) wScale, (double) MASK_FILL)
                    .build();

            for (int i = 0; i < warmupIters; i++) {
                Nd4j.exec(op);
            }
            Nd4j.getExecutioner().commit();

            double[] trialUs = new double[trials];
            for (int tr = 0; tr < trials; tr++) {
                long t0 = System.nanoTime();
                for (int i = 0; i < benchIters; i++) {
                    Nd4j.exec(op);
                }
                Nd4j.getExecutioner().commit();
                long t1 = System.nanoTime();
                trialUs[tr] = (t1 - t0) / (1000.0 * benchIters);
            }
            Arrays.sort(trialUs);
            double medianUs = trialUs[trials / 2];
            double keysPerMs = (double) Tk / (medianUs / 1000.0);

            System.out.printf(
                    "DSA_INT8_BENCH backend=%s dist=%s Tk=%d Hidx=%d Didx=%d topK=%d median_us=%.2f keys_per_ms=%.1f%n",
                    backendName, dist, Tk, Hidx, Didx, topK, medianUs, keysPerMs);

            float[] maskOut = effMask.reshape(Tk).toFloatVector();
            int kept = 0;
            for (float v : maskOut) {
                if (v > -1.0e4f) kept++;
            }
            assertTrue(kept >= topK, "Must retain at least topK keys, got " + kept);

            idxQ.close();
            idxK.close();
            idxW.close();
            pastInt8.close();
            causalMask.close();
            cachePosArr.close();
            effMask.close();
        }
    }
}
