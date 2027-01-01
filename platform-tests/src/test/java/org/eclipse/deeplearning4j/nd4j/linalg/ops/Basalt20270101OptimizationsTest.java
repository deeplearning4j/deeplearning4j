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

import org.bytedeco.javacpp.BytePointer;
import org.eclipse.deeplearning4j.llm.generation.ExternalEngramTableStore;
import org.eclipse.deeplearning4j.llm.generation.kvcache.SpeculativeKVCacheManager;
import org.eclipse.deeplearning4j.llm.generation.speculative.TreeAttentionVerifier;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end CUDA + CPU parity tests for the approved 2027-01-01 Basalt optimizations:
 * <ul>
 *   <li>PR #5641: Raw-SMEM NVFP4 MMA prefill/verify ({@code seqQ >= 16}, {@code headDim = 64/128/256})
 *       and {@code headDim = 256, G = 8} Split-KV decode</li>
 *   <li>PR #5666: Unrolled {@code 2816 x 704} Gemma-4 NVFP4 routed MoE ({@code KC=176} Gate+Up +
 *       4-rows/warp {@code sub8} Down)</li>
 *   <li>PR #5418: NVFP4 KV pool spare-row 2-branch fork compaction (row-inline + separate 3D scales)</li>
 *   <li>PR #5574: OCP MXFP8 Engram row format ({@code 33 B/32 elems}) + GPU/CPU {@code kv_cache_dequantize(format=5)}</li>
 * </ul>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class Basalt20270101OptimizationsTest extends BaseNd4jTestWithBackends {

    private static final int KV_FORMAT_NVFP4 = 4;
    private static final int KV_FORMAT_MXFP8 = 5;

    private static final float[] E2M1_LUT = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    private static INDArray createUnsignedByteArray(byte[] bytes, long... shape) {
        INDArray arr = Nd4j.createUninitialized(DataType.UINT8, shape, 'c');
        new BytePointer(arr.data().pointer()).capacity(bytes.length).put(bytes);
        Nd4j.getAffinityManager().tagLocation(arr, AffinityManager.Location.HOST);
        return arr;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Basalt #5641: Raw-SMEM NVFP4 MMA prefill/verify (HD=64/128/256) + HD=256 GQA=8 Split-KV parity")
    public void testNvfp4RawSmemMmaPrefillAndHd256Gqa8SplitKvParity(Nd4jBackend backend) {
        // {batch, seqQ, seqKV, qHeads, kvHeads, headDim, withCurrentWindow}
        int[][] configs = new int[][]{
                {1, 32, 128, 4, 2,  64, 0}, // Pure-cache raw-SMEM MMA HD=64
                {1, 32, 128, 8, 2, 128, 0}, // Pure-cache raw-SMEM MMA HD=128
                {1, 32, 128, 4, 1, 256, 0}, // Pure-cache raw-SMEM MMA HD=256 (144 B/row cp.async.cg!)
                {1, 16,  96, 8, 2, 128, 1}, // Mixed cache + currentWindow NVFP4 MMA HD=128
                {1,  1, 256, 8, 1, 256, 0}, // Split-KV decode HD=256 GQA=8 (kMaxG=8, kMaxCols=8)
        };
        DataType[] dtypes = new DataType[]{DataType.BFLOAT16, DataType.FLOAT};

        for (DataType dt : dtypes) {
            for (int idx = 0; idx < configs.length; idx++) {
                int batch = configs[idx][0];
                int seqQ = configs[idx][1];
                int seqKV = configs[idx][2];
                int qHeads = configs[idx][3];
                int kvHeads = configs[idx][4];
                int headDim = configs[idx][5];
                boolean withWin = configs[idx][6] == 1;
                int codeBytes = headDim / 2 + headDim / 16;

                Nd4j.getRandom().setSeed(5641L + idx * 31L + dt.ordinal() * 7L);
                INDArray kFloat = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHeads, headDim).muli(0.25f);
                INDArray vFloat = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHeads, headDim).muli(0.25f);

                INDArray kSep = Nd4j.create(DataType.INT8, batch, seqKV, kvHeads, codeBytes);
                INDArray kSc = Nd4j.create(DataType.FLOAT, batch, seqKV, kvHeads);
                INDArray vSep = Nd4j.create(DataType.INT8, batch, seqKV, kvHeads, codeBytes);
                INDArray vSc = Nd4j.create(DataType.FLOAT, batch, seqKV, kvHeads);
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                        .addInputs(kFloat).addOutputs(kSep, kSc).addIntegerArguments(KV_FORMAT_NVFP4).build());
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                        .addInputs(vFloat).addOutputs(vSep, vSc).addIntegerArguments(KV_FORMAT_NVFP4).build());

                INDArray kDeq = Nd4j.create(DataType.FLOAT, batch, seqKV, kvHeads, headDim);
                INDArray vDeq = Nd4j.create(DataType.FLOAT, batch, seqKV, kvHeads, headDim);
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_dequantize")
                        .addInputs(kSep, kSc).addOutputs(kDeq).addIntegerArguments(KV_FORMAT_NVFP4, headDim).build());
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_dequantize")
                        .addInputs(vSep, vSc).addOutputs(vDeq).addIntegerArguments(KV_FORMAT_NVFP4, headDim).build());

                INDArray kInline = Nd4j.create(DataType.INT8, batch, seqKV, kvHeads, codeBytes + 4);
                INDArray vInline = Nd4j.create(DataType.INT8, batch, seqKV, kvHeads, codeBytes + 4);
                INDArray dSk = Nd4j.create(DataType.FLOAT, 1);
                INDArray dSv = Nd4j.create(DataType.FLOAT, 1);
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                        .addInputs(kFloat).addOutputs(kInline, dSk).addIntegerArguments(KV_FORMAT_NVFP4, 1).build());
                Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                        .addInputs(vFloat).addOutputs(vInline, dSv).addIntegerArguments(KV_FORMAT_NVFP4, 1).build());

                INDArray qF32 = Nd4j.randn(DataType.FLOAT, batch, seqQ, qHeads, headDim).muli(0.25f);
                INDArray qIn = dt == DataType.FLOAT ? qF32 : qF32.castTo(dt);
                // dot_product_attention_v2 requires 4D [batch, seqQ, kvHeads, headDim] current K/V window.
                // History rows [0..cachePos-1] are read from the NVFP4 cache (pure-cache tiles hit the raw-SMEM
                // NVFP4 MMA path on HD=64/128/256; seqQ=1 HD=256 GQA=8 hits Split-KV <T,B,8,8>).
                INDArray curKF32 = Nd4j.randn(DataType.FLOAT, batch, seqQ, kvHeads, headDim).muli(0.25f);
                INDArray curVF32 = Nd4j.randn(DataType.FLOAT, batch, seqQ, kvHeads, headDim).muli(0.25f);
                INDArray curKIn = dt == DataType.FLOAT ? curKF32 : curKF32.castTo(dt);
                INDArray curVIn = dt == DataType.FLOAT ? curVF32 : curVF32.castTo(dt);
                long cachePosVal = seqKV - seqQ;
                INDArray cachePos = Nd4j.scalar(DataType.INT64, cachePosVal);

                INDArray outNvfp4 = Nd4j.create(dt, batch, seqQ, qHeads, headDim);
                DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                        .addInputs(qIn, curVIn, curKIn, Nd4j.empty(dt), Nd4j.empty(dt),
                                kInline, vInline, cachePos)
                        .addOutputs(outNvfp4)
                        .addFloatingPointArguments(1.0 / Math.sqrt(headDim))
                        .addBooleanArguments(true)
                        .addIntegerArguments(0, KV_FORMAT_NVFP4)
                        .build();
                Nd4j.getExecutioner().exec(op);

                // Build exact dequantized FP32 reference K/V over [0..cachePos-1] + currentWindow [cachePos..seqKV-1]
                INDArray kRef = kDeq.dup();
                INDArray vRef = vDeq.dup();
                INDArray curKRef = dt == DataType.FLOAT ? curKF32 : curKIn.castTo(DataType.FLOAT);
                INDArray curVRef = dt == DataType.FLOAT ? curVF32 : curVIn.castTo(DataType.FLOAT);
                kRef.get(NDArrayIndex.all(), NDArrayIndex.interval(cachePosVal, seqKV),
                        NDArrayIndex.all(), NDArrayIndex.all()).assign(curKRef);
                vRef.get(NDArrayIndex.all(), NDArrayIndex.interval(cachePosVal, seqKV),
                        NDArrayIndex.all(), NDArrayIndex.all()).assign(curVRef);
                if (dt != DataType.FLOAT) {
                    curKRef.close();
                    curVRef.close();
                }
                INDArray qRef = dt == DataType.FLOAT ? qF32 : qIn.castTo(DataType.FLOAT);
                INDArray refOut = computeCausalGqaRef(qRef, kRef, vRef, cachePosVal, 1.0 / Math.sqrt(headDim));

                INDArray actF32 = dt == DataType.FLOAT ? outNvfp4 : outNvfp4.castTo(DataType.FLOAT);
                assertFalse(actF32.isNaN().any(), "NaN in NVFP4 attention output for idx=" + idx + " dt=" + dt);
                double maxDiff = Transforms.abs(actF32.sub(refOut)).maxNumber().doubleValue();
                // fusedGQAPrefillQuantisedMmaKernel runs BF16 Tensor Core MMA for seqQ>=16 (both FLOAT & BF16),
                // while seqQ==1 Split-KV decode runs pure FP32 accumulation (<1e-4 for FLOAT).
                double tol = (seqQ >= 16 || dt == DataType.BFLOAT16) ? 1.5e-2 : 1e-4;
                assertTrue(maxDiff < tol,
                        "Basalt #5641 NVFP4 attention parity failed for dt=" + dt + " seqQ=" + seqQ
                                + " HD=" + headDim + " qH=" + qHeads + " kvH=" + kvHeads
                                + " withWin=" + withWin + " maxDiff=" + maxDiff);

                kFloat.close(); vFloat.close(); kSep.close(); kSc.close(); vSep.close(); vSc.close();
                kDeq.close(); vDeq.close(); kInline.close(); vInline.close(); dSk.close(); dSv.close();
                qF32.close(); if (qIn != qF32) qIn.close();
                curKF32.close(); curVF32.close();
                if (curKIn != curKF32) curKIn.close();
                if (curVIn != curVF32) curVIn.close();
                cachePos.close(); outNvfp4.close();
                kRef.close(); vRef.close(); if (qRef != qF32) qRef.close();
                refOut.close(); if (actF32 != outNvfp4) actF32.close();
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Basalt #5666: Unrolled 2816x704 Gemma-4 NVFP4 routed MoE parity vs FP32 reference")
    public void testGemma4Unrolled2816x704Nvfp4MoeParity(Nd4jBackend backend) {
        final int T = 1;
        final int D = 2816;
        final int H = 704;
        final int E = 4;
        final int K = 2;
        final byte[] validScales = {0x20, 0x24, 0x28, 0x2C, 0x30, 0x34, 0x38, 0x3C, 0x40};
        Random rng = new Random(5666L);

        for (boolean bf16 : new boolean[]{false, true}) {
            float[] xRaw = new float[T * D];
            for (int i = 0; i < xRaw.length; i++) {
                xRaw[i] = (rng.nextFloat() - 0.5f) * 0.2f;
            }
            INDArray xF32 = Nd4j.createFromArray(xRaw).reshape('c', 1, T, D);
            INDArray xIn = bf16 ? xF32.castTo(DataType.BFLOAT16) : xF32;
            float[] xRef = (bf16 ? xIn.castTo(DataType.FLOAT) : xF32).data().asFloat();

            byte[] wUpBytes = new byte[E * 2 * H * (D / 2)];
            byte[] sUpBytes = new byte[E * 2 * H * (D / 16)];
            float[] gUpVals = new float[E * 2];
            byte[] wDnBytes = new byte[E * D * (H / 2)];
            byte[] sDnBytes = new byte[E * D * (H / 16)];
            float[] gDnVals = new float[E];
            rng.nextBytes(wUpBytes);
            rng.nextBytes(wDnBytes);
            for (int i = 0; i < sUpBytes.length; i++) sUpBytes[i] = validScales[rng.nextInt(validScales.length)];
            for (int i = 0; i < sDnBytes.length; i++) sDnBytes[i] = validScales[rng.nextInt(validScales.length)];
            for (int e = 0; e < E; e++) {
                gUpVals[e * 2] = 0.04f + 0.02f * (e + 1);
                gUpVals[e * 2 + 1] = 0.03f + 0.02f * (e + 1);
                gDnVals[e] = 0.02f + 0.01f * (e + 1);
            }

            int[] idxRaw = new int[]{1, 3};
            float[] wgtRaw = new float[]{0.6f, 0.4f};

            float[] refOut = new float[D];
            for (int k = 0; k < K; k++) {
                int e = idxRaw[k];
                float rw = wgtRaw[k];
                float[] inter = new float[H];
                for (int h = 0; h < H; h++) {
                    float gAcc = 0f, uAcc = 0f;
                    int gRowOff = (e * 2 * H + h) * (D / 2);
                    int gScOff = (e * 2 * H + h) * (D / 16);
                    int uRowOff = (e * 2 * H + H + h) * (D / 2);
                    int uScOff = (e * 2 * H + H + h) * (D / 16);
                    for (int b = 0; b < D / 16; b++) {
                        float sg = ExternalEngramTableStore.decodeSignedE4m3fn(sUpBytes[gScOff + b]);
                        float su = ExternalEngramTableStore.decodeSignedE4m3fn(sUpBytes[uScOff + b]);
                        float gs = 0f, us = 0f;
                        for (int j = 0; j < 8; j++) {
                            float x0 = xRef[b * 16 + j * 2];
                            float x1 = xRef[b * 16 + j * 2 + 1];
                            int pg = wUpBytes[gRowOff + b * 8 + j] & 0xFF;
                            int pu = wUpBytes[uRowOff + b * 8 + j] & 0xFF;
                            gs += x0 * E2M1_LUT[pg & 0xF] + x1 * E2M1_LUT[(pg >>> 4) & 0xF];
                            us += x0 * E2M1_LUT[pu & 0xF] + x1 * E2M1_LUT[(pu >>> 4) & 0xF];
                        }
                        gAcc += gs * sg;
                        uAcc += us * su;
                    }
                    float gv = gAcc * gUpVals[e * 2];
                    float uv = uAcc * gUpVals[e * 2 + 1];
                    inter[h] = (float) (gv / (1.0 + Math.exp(-gv))) * uv;
                }
                for (int d = 0; d < D; d++) {
                    float acc = 0f;
                    int dRowOff = (e * D + d) * (H / 2);
                    int dScOff = (e * D + d) * (H / 16);
                    for (int b = 0; b < H / 16; b++) {
                        float sd = ExternalEngramTableStore.decodeSignedE4m3fn(sDnBytes[dScOff + b]);
                        float ds = 0f;
                        for (int j = 0; j < 8; j++) {
                            int pd = wDnBytes[dRowOff + b * 8 + j] & 0xFF;
                            ds += inter[b * 16 + j * 2] * E2M1_LUT[pd & 0xF]
                                    + inter[b * 16 + j * 2 + 1] * E2M1_LUT[(pd >>> 4) & 0xF];
                        }
                        acc += ds * sd;
                    }
                    refOut[d] += rw * gDnVals[e] * acc;
                }
            }

            INDArray wUpArr = createUnsignedByteArray(wUpBytes, E, 2 * H, D / 2);
            INDArray sUpArr = createUnsignedByteArray(sUpBytes, E, 2 * H, D / 16);
            INDArray gUpArr = Nd4j.createFromArray(gUpVals).reshape('c', E, 2);
            INDArray wDnArr = createUnsignedByteArray(wDnBytes, E, D, H / 2);
            INDArray sDnArr = createUnsignedByteArray(sDnBytes, E, D, H / 16);
            INDArray gDnArr = Nd4j.createFromArray(gDnVals);
            INDArray topkIdx = Nd4j.createFromArray(idxRaw).reshape('c', 1, T, K);
            INDArray topkWgt = Nd4j.createFromArray(wgtRaw).reshape('c', 1, T, K);

            INDArray out = Nd4j.exec(MoeIndexedFfn.nvfp4(
                    xIn, wUpArr, wDnArr, topkIdx, topkWgt, sUpArr, sDnArr, gUpArr, gDnArr,
                    MoeIndexedFfn.ACT_SWIGLU, 0.0f, false))[0];
            assertFalse(out.isNaN().any(), "NaN in Gemma-4 2816x704 NVFP4 MoE output bf16=" + bf16);
            float[] act = (out.dataType() == DataType.FLOAT ? out : out.castTo(DataType.FLOAT)).data().asFloat();
            double maxAbs = 0.0, refMax = 1e-6;
            for (int d = 0; d < D; d++) {
                maxAbs = Math.max(maxAbs, Math.abs(refOut[d] - act[d]));
                refMax = Math.max(refMax, Math.abs(refOut[d]));
            }
            double tol = bf16 ? 1.5e-2 : 5e-4;
            assertTrue(maxAbs / refMax < tol,
                    "Basalt #5666 Gemma-4 2816x704 NVFP4 MoE parity failed bf16=" + bf16
                            + " maxAbs=" + maxAbs + " refMax=" + refMax + " rel=" + (maxAbs / refMax));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Basalt #5418: NVFP4 KV pool spare-row 2-branch fork compaction (row-inline + separate 3D scales)")
    public void testNvfp4KvPoolSpareRowForkCompaction(Nd4jBackend backend) {
        final int batch = 1;
        final int pastSeq = 4;
        final int headDim = 128;
        final int kvHeads = 2;
        final int qHeads = 4;
        final int rowInlineBytes = SpeculativeKVCacheManager.nvfp4RowBytes(headDim, true);
        final int sepCodeBytes = SpeculativeKVCacheManager.nvfp4RowBytes(headDim, false);
        assertEquals(76, rowInlineBytes);
        assertEquals(72, sepCodeBytes);

        // Build 2-branch spare-row plan: root(10) + primary[20, 30, 40], alt(99) at forkPos=1 -> flat alt row = 4.
        TreeAttentionVerifier.SpareRowPlan plan = TreeAttentionVerifier.buildSpareRowTwoBranchPlan(
                10, new int[]{20, 30, 40}, 1, 99, pastSeq);
        INDArray logits = Nd4j.zeros(DataType.FLOAT, plan.getTreeSize(), 128);
        logits.putScalar(0, 20, 10.0f);  // pos 0 accepts primary[0] = 20
        logits.putScalar(1, 99, 10.0f);  // pos 1 diverges to alt = 99 (row 4!)
        logits.putScalar(4, 77, 10.0f);  // alt row bonus token = 77
        TreeAttentionVerifier.SpareRowVerificationResult ver = TreeAttentionVerifier.verifySpareRowTwoBranch(plan, logits);
        assertTrue(ver.isUsedAlternateBranch());
        assertArrayEquals(new int[]{0, 1, 4}, ver.getAcceptedFlatRowIndices());

        int totalRows = pastSeq + plan.getTreeSize(); // 4 + 5 = 9
        Nd4j.getRandom().setSeed(5418L);
        INDArray kFloat = Nd4j.randn(DataType.FLOAT, batch, totalRows, kvHeads, headDim).muli(0.4f);
        INDArray vFloat = Nd4j.randn(DataType.FLOAT, batch, totalRows, kvHeads, headDim).muli(0.4f);

        // Quantize both row-inline NVFP4 [1, 9, 2, 76] and separate-scale NVFP4 [1, 9, 2, 72] + 3D scales [1, 9, 2]
        INDArray kInline = Nd4j.create(DataType.INT8, batch, totalRows, kvHeads, rowInlineBytes);
        INDArray vInline = Nd4j.create(DataType.INT8, batch, totalRows, kvHeads, rowInlineBytes);
        INDArray dSk = Nd4j.create(DataType.FLOAT, 1);
        INDArray dSv = Nd4j.create(DataType.FLOAT, 1);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                .addInputs(kFloat).addOutputs(kInline, dSk).addIntegerArguments(KV_FORMAT_NVFP4, 1).build());
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                .addInputs(vFloat).addOutputs(vInline, dSv).addIntegerArguments(KV_FORMAT_NVFP4, 1).build());

        INDArray kSep = Nd4j.create(DataType.INT8, batch, totalRows, kvHeads, sepCodeBytes);
        INDArray kSc = Nd4j.create(DataType.FLOAT, batch, totalRows, kvHeads);
        INDArray vSep = Nd4j.create(DataType.INT8, batch, totalRows, kvHeads, sepCodeBytes);
        INDArray vSc = Nd4j.create(DataType.FLOAT, batch, totalRows, kvHeads);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                .addInputs(kFloat).addOutputs(kSep, kSc).addIntegerArguments(KV_FORMAT_NVFP4).build());
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_quantize")
                .addInputs(vFloat).addOutputs(vSep, vSc).addIntegerArguments(KV_FORMAT_NVFP4).build());

        // Snapshot expected alternate row (slot pastSeq + 4 = 8) BEFORE compaction
        INDArray expectedKInlineAlt = kInline.get(NDArrayIndex.all(), NDArrayIndex.point(pastSeq + 4),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        INDArray expectedKScAlt = kSc.get(NDArrayIndex.all(), NDArrayIndex.point(pastSeq + 4),
                NDArrayIndex.all()).dup();

        Map<String, INDArray> kvMap = new LinkedHashMap<>();
        kvMap.put("k_inline", kInline);
        kvMap.put("v_inline", vInline);
        kvMap.put("k_sep", kSep);
        kvMap.put("k_scale", kSc);
        kvMap.put("v_sep", vSep);
        kvMap.put("v_scale", vSc);

        SpeculativeKVCacheManager mgr = new SpeculativeKVCacheManager();
        AtomicReference<long[]> committedPos = new AtomicReference<>();
        long newPos = mgr.commitSpareRowAcceptedRows(
                kvMap, ver.getAcceptedFlatRowIndices(), pastSeq, 1, committedPos::set);
        assertEquals(pastSeq + 3, newPos);
        assertArrayEquals(new long[]{4L, 5L, 6L}, committedPos.get());

        // Verify slot 6 (pastSeq + 2) now holds bit-exact alt row (was slot 8) in BOTH 4D inline & 3D scale buffers!
        INDArray actualKInlineSlot6 = kInline.get(NDArrayIndex.all(), NDArrayIndex.point(pastSeq + 2),
                NDArrayIndex.all(), NDArrayIndex.all());
        INDArray actualKScSlot6 = kSc.get(NDArrayIndex.all(), NDArrayIndex.point(pastSeq + 2),
                NDArrayIndex.all());
        assertEquals(0.0, Transforms.abs(actualKInlineSlot6.castTo(DataType.FLOAT)
                .sub(expectedKInlineAlt.castTo(DataType.FLOAT))).maxNumber().doubleValue(), 0.0);
        assertEquals(0.0, Transforms.abs(actualKScSlot6.sub(expectedKScAlt)).maxNumber().doubleValue(), 0.0);

        // Run dot_product_attention_v2(NVFP4) over compacted row-inline cache [0..newPos-1] + 1 new decode token at newPos!
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, 1, qHeads, headDim).muli(0.25f);
        INDArray curK = Nd4j.randn(DataType.FLOAT, batch, 1, kvHeads, headDim).muli(0.25f);
        INDArray curV = Nd4j.randn(DataType.FLOAT, batch, 1, kvHeads, headDim).muli(0.25f);
        INDArray outCompacted = Nd4j.create(DataType.FLOAT, batch, 1, qHeads, headDim);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(q, curV, curK,
                        Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                        kInline, vInline, Nd4j.scalar(DataType.INT64, newPos))
                .addOutputs(outCompacted)
                .addFloatingPointArguments(1.0 / Math.sqrt(headDim))
                .addBooleanArguments(true)
                .addIntegerArguments(0, KV_FORMAT_NVFP4)
                .build());

        INDArray cleanKInline = kInline.get(NDArrayIndex.all(), NDArrayIndex.interval(0, newPos + 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
        INDArray cleanVInline = vInline.get(NDArrayIndex.all(), NDArrayIndex.interval(0, newPos + 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
        INDArray outClean = Nd4j.create(DataType.FLOAT, batch, 1, qHeads, headDim);
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(q, curV, curK,
                        Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                        cleanKInline, cleanVInline, Nd4j.scalar(DataType.INT64, newPos))
                .addOutputs(outClean)
                .addFloatingPointArguments(1.0 / Math.sqrt(headDim))
                .addBooleanArguments(true)
                .addIntegerArguments(0, KV_FORMAT_NVFP4)
                .build());
        assertEquals(0.0, Transforms.abs(outCompacted.sub(outClean)).maxNumber().doubleValue(), 1e-6);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Basalt #5574: OCP MXFP8 Engram row encoding + GPU/CPU kv_cache_dequantize(format=5) 0-ULP parity")
    public void testMxfp8EngramGpuAndCpuDequantParity(Nd4jBackend backend) throws IOException {
        assertEquals(ExternalEngramTableStore.RowEncoding.MXFP8,
                ExternalEngramTableStore.RowEncoding.fromGgmlType(ExternalEngramTableStore.GGML_TYPE_MXFP8));
        assertEquals(ExternalEngramTableStore.RowEncoding.MXFP8,
                ExternalEngramTableStore.RowEncoding.inferFromPath(Path.of("Hy4.1-flash-Engram-MXFP8.gguf")));

        // 1. Exhaustive 256 signed E4M3FN byte x UE8M0 exponent bit-exact check via kv_cache_dequantize(format=5)
        final int numRows = 8;
        final int rowLen = 64; // 2 blocks of 32 elems -> 66 bytes/row
        final int rowBytes = ExternalEngramTableStore.RowEncoding.MXFP8.rowBytes(rowLen);
        assertEquals(66, rowBytes);

        int[] ue8m0Samples = {0, 1, 64, 120, 127, 130, 140, 200};
        byte[] rawTable = new byte[numRows * rowBytes];
        for (int r = 0; r < numRows; r++) {
            for (int blk = 0; blk < 2; blk++) {
                int off = r * rowBytes + blk * 33;
                rawTable[off] = (byte) ue8m0Samples[(r + blk) % ue8m0Samples.length];
                for (int j = 0; j < 32; j++) {
                    // Sweep all 256 byte values excluding E4M3 NaN (0x7F, 0xFF)
                    int code = ((r * 64 + blk * 32 + j) * 7 + 3) & 0xFF;
                    if (code == 0x7F || code == 0xFF) code = 0x38;
                    rawTable[off + 1 + j] = (byte) code;
                }
            }
        }

        Path tmpFile = Files.createTempFile("engram-mxfp8-test-", ".bin");
        try {
            Files.write(tmpFile, rawTable);
            ExternalEngramTableStore.HashParams params = new ExternalEngramTableStore.HashParams(
                    2, 2, 0L,
                    new long[]{1315423911L, 2654435761L},
                    new long[]{4L, 4L},
                    new long[]{0L, 4L},
                    null);
            try (ExternalEngramTableStore store = new ExternalEngramTableStore(
                    tmpFile, 0L, numRows, rowLen, ExternalEngramTableStore.RowEncoding.MXFP8, 16)) {
                int[] tokens = new int[]{11, 22, 33, 44, 55};
                long[] rowIds = ExternalEngramTableStore.computeRowIds(params, tokens, null);

                // GPU/CPU native gatherForTokens -> FLOAT must match CPU decodeMxfp8Row 0-ULP bit-for-bit!
                INDArray gatheredF32 = store.gatherForTokens(params, tokens, null, DataType.FLOAT);
                assertArrayEquals(new long[]{1, tokens.length, params.columns * rowLen}, gatheredF32.shape());
                float[] actual = gatheredF32.data().asFloat();

                for (int t = 0; t < tokens.length; t++) {
                    for (int col = 0; col < params.columns; col++) {
                        long rowId = rowIds[t * params.columns + col];
                        float[] expected = store.readRow(rowId);
                        int base = t * params.columns * rowLen + col * rowLen;
                        for (int d = 0; d < rowLen; d++) {
                            assertEquals(Float.floatToIntBits(expected[d]), Float.floatToIntBits(actual[base + d]),
                                    "Bit-exact MXFP8 mismatch at t=" + t + " col=" + col + " d=" + d
                                            + " expected=" + expected[d] + " actual=" + actual[base + d]);
                        }
                    }
                }

                // Also verify direct BFLOAT16 and HALF dequantization output dtypes (bit-exact including +/-Inf for FP16 overflow)!
                INDArray gatheredBf16 = store.gatherForTokens(params, tokens, null, DataType.BFLOAT16);
                assertEquals(DataType.BFLOAT16, gatheredBf16.dataType());
                INDArray bf16Ref = gatheredF32.castTo(DataType.BFLOAT16);
                float[] bf16Act = gatheredBf16.castTo(DataType.FLOAT).data().asFloat();
                float[] bf16Exp = bf16Ref.castTo(DataType.FLOAT).data().asFloat();
                for (int i = 0; i < bf16Act.length; i++) {
                    assertEquals(Float.floatToIntBits(bf16Exp[i]), Float.floatToIntBits(bf16Act[i]),
                            "Bit-exact BF16 MXFP8 mismatch at idx=" + i);
                }

                INDArray gatheredFp16 = store.gatherForTokens(params, tokens, null, DataType.HALF);
                assertEquals(DataType.HALF, gatheredFp16.dataType());
                INDArray fp16Ref = gatheredF32.castTo(DataType.HALF);
                float[] fp16Act = gatheredFp16.castTo(DataType.FLOAT).data().asFloat();
                float[] fp16Exp = fp16Ref.castTo(DataType.FLOAT).data().asFloat();
                for (int i = 0; i < fp16Act.length; i++) {
                    assertEquals(Float.floatToIntBits(fp16Exp[i]), Float.floatToIntBits(fp16Act[i]),
                            "Bit-exact FP16 MXFP8 mismatch at idx=" + i);
                }

                gatheredF32.close();
                gatheredBf16.close();
                bf16Ref.close();
                gatheredFp16.close();
                fp16Ref.close();
            }

            // Direct kv_cache_dequantize(format=5) with non-unit per-row scales
            INDArray rawArr = createUnsignedByteArray(rawTable, numRows, rowBytes);
            INDArray scales = Nd4j.createFromArray(new float[]{0.5f, 1.0f, 1.5f, 2.0f, 0.25f, 3.0f, 0.75f, 1.25f});
            INDArray outScaled = Nd4j.create(DataType.FLOAT, numRows, rowLen);
            Nd4j.getExecutioner().exec(DynamicCustomOp.builder("kv_cache_dequantize")
                    .addInputs(rawArr, scales)
                    .addOutputs(outScaled)
                    .addIntegerArguments(KV_FORMAT_MXFP8, rowLen)
                    .build());
            float[] scaledAct = outScaled.data().asFloat();
            float[] scArr = scales.data().asFloat();
            float[] rowRef = new float[rowLen];
            for (int r = 0; r < numRows; r++) {
                ByteBuffer slice = ByteBuffer.wrap(rawTable, r * rowBytes, rowBytes);
                ExternalEngramTableStore.decodeMxfp8Row(slice, rowRef, rowLen);
                for (int d = 0; d < rowLen; d++) {
                    float exp = rowRef[d] * scArr[r];
                    assertEquals(exp, scaledAct[r * rowLen + d], Math.max(1e-6f, Math.abs(exp) * 1e-6f));
                }
            }
            rawArr.close();
            scales.close();
            outScaled.close();
        } finally {
            Files.deleteIfExists(tmpFile);
        }
    }

    /** Simple exact FP32 causal GQA reference matching dot_product_attention_v2(cachePosVal). */
    private static INDArray computeCausalGqaRef(INDArray q, INDArray k, INDArray v, long cachePosVal, double scale) {
        int batch = (int) q.size(0);
        int seqQ = (int) q.size(1);
        int qHeads = (int) q.size(2);
        int headDim = (int) q.size(3);
        int seqKV = (int) k.size(1);
        int kvHeads = (int) k.size(2);
        int group = qHeads / kvHeads;

        float[] qArr = q.data().asFloat();
        float[] kArr = k.data().asFloat();
        float[] vArr = v.data().asFloat();
        float[] out = new float[batch * seqQ * qHeads * headDim];

        for (int b = 0; b < batch; b++) {
            for (int qi = 0; qi < seqQ; qi++) {
                long qPos = cachePosVal + qi;
                int maxKv = (int) Math.min(seqKV, qPos + 1);
                for (int h = 0; h < qHeads; h++) {
                    int kvh = h / group;
                    int qOff = ((b * seqQ + qi) * qHeads + h) * headDim;
                    double[] scores = new double[maxKv];
                    double maxS = Double.NEGATIVE_INFINITY;
                    for (int ki = 0; ki < maxKv; ki++) {
                        int kOff = ((b * seqKV + ki) * kvHeads + kvh) * headDim;
                        double dot = 0.0;
                        for (int d = 0; d < headDim; d++) {
                            dot += (double) qArr[qOff + d] * (double) kArr[kOff + d];
                        }
                        scores[ki] = dot * scale;
                        if (scores[ki] > maxS) maxS = scores[ki];
                    }
                    double sum = 0.0;
                    for (int ki = 0; ki < maxKv; ki++) {
                        scores[ki] = Math.exp(scores[ki] - maxS);
                        sum += scores[ki];
                    }
                    for (int d = 0; d < headDim; d++) {
                        double acc = 0.0;
                        for (int ki = 0; ki < maxKv; ki++) {
                            int vOff = ((b * seqKV + ki) * kvHeads + kvh) * headDim;
                            acc += (scores[ki] / sum) * (double) vArr[vOff + d];
                        }
                        out[qOff + d] = (float) acc;
                    }
                }
            }
        }
        return Nd4j.createFromArray(out).reshape('c', batch, seqQ, qHeads, headDim);
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
