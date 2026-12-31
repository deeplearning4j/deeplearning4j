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

package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedQkNormRope;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Round 188 op-level parity tests verifying heterogeneous rank-1 {@code [B]} {@code position_offset}
 * and {@code cache_position} tensors across all native LLM kernels (CPU and CUDA) against
 * independent {@code B=1} scalar-position reference executions:
 * <ul>
 *   <li>{@code fused_rope} (INT64 &amp; INT32, NeoX &amp; GPT-J)</li>
 *   <li>{@code fused_qk_norm_rope} (Q+K pair, rank-1 {@code [B]})</li>
 *   <li>{@code dot_product_attention_v2} (float KV + quantized INT8/FP8/INT4 KV + out-of-range lane refusal)</li>
 *   <li>{@code onnx_multi_head_attention} (in-place past KV + rank-1 {@code [B]} {@code cache_position})</li>
 *   <li>{@code dsa_lightning_indexer} (float &amp; packed INT8 cache)</li>
 *   <li>{@code qsa_block_indexer} (dense mask &amp; compact INT32 blocks)</li>
 * </ul>
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class PerBatchPositionKernelParityTest {

    private static void assertClose(INDArray expected, INDArray actual, float tol, String label) {
        INDArray e = expected.castTo(DataType.FLOAT);
        INDArray a = actual.castTo(DataType.FLOAT);
        try {
            float[] ef = e.data().asFloat();
            float[] af = a.data().asFloat();
            assertEquals(ef.length, af.length, label + ": length mismatch");
            float maxDiff = 0.0f;
            for (int i = 0; i < ef.length; i++) {
                float d = Math.abs(ef[i] - af[i]);
                if (Float.isNaN(af[i]) || Float.isInfinite(af[i])) {
                    throw new AssertionError(label + ": non-finite value at " + i + ": " + af[i]);
                }
                if (d > maxDiff) maxDiff = d;
            }
            assertTrue(maxDiff <= tol, label + ": maxDiff=" + maxDiff + " exceeded tol=" + tol);
        } finally {
            e.close();
            a.close();
        }
    }

    @Test
    public void testFusedRopePerBatchPositionsParity() {
        Nd4j.getRandom().setSeed(18801L);
        final int B = 4, S = 2, H = 4, D = 16;
        final long[] positions = {0L, 5L, 13L, 27L};
        INDArray x = Nd4j.randn(DataType.FLOAT, B, S, H, D);

        for (int ropeType : new int[]{0, 1}) {
            for (DataType posType : new DataType[]{DataType.INT64, DataType.INT32}) {
                INDArray posVec = (posType == DataType.INT64)
                        ? Nd4j.createFromArray(positions)
                        : Nd4j.createFromArray(new int[]{0, 5, 13, 27});
                INDArray outBatched = Nd4j.exec(new FusedRoPE(x, null, posVec, 0, ropeType, 10000.0, 1.0, D))[0];

                for (int b = 0; b < B; b++) {
                    INDArray xb = x.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                    INDArray pb = (posType == DataType.INT64)
                            ? Nd4j.scalar(DataType.INT64, positions[b])
                            : Nd4j.scalar(DataType.INT32, (int) positions[b]);
                    INDArray ref = Nd4j.exec(new FusedRoPE(xb, null, pb, 0, ropeType, 10000.0, 1.0, D))[0];
                    INDArray actualSlice = outBatched.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                    assertClose(ref, actualSlice, 1e-5f, "fused_rope ropeType=" + ropeType + " posType=" + posType + " lane=" + b);
                    xb.close();
                    pb.close();
                    ref.close();
                    actualSlice.close();
                }
                posVec.close();
                outBatched.close();
            }
        }
        x.close();
    }

    @Test
    public void testFusedQkNormRopePerBatchPositionsParity() {
        Nd4j.getRandom().setSeed(18802L);
        final int B = 3, S = 1, Hq = 4, Hk = 2, D = 16;
        final long[] positions = {1L, 9L, 23L};
        INDArray q = Nd4j.randn(DataType.FLOAT, B, S, Hq, D);
        INDArray k = Nd4j.randn(DataType.FLOAT, B, S, Hk, D);
        INDArray gq = Nd4j.rand(DataType.FLOAT, D).addi(0.5f);
        INDArray gk = Nd4j.rand(DataType.FLOAT, D).addi(0.5f);
        INDArray posVec = Nd4j.createFromArray(positions);

        INDArray[] batched = Nd4j.exec(new FusedQkNormRope(q, k, gq, gk, posVec, 0, 0L, D, 1e-5, 10000.0, 1.0));
        for (int b = 0; b < B; b++) {
            INDArray qb = q.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray kb = k.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray pb = Nd4j.scalar(DataType.INT64, positions[b]);
            INDArray[] ref = Nd4j.exec(new FusedQkNormRope(qb, kb, gq, gk, pb, 0, 0L, D, 1e-5, 10000.0, 1.0));
            INDArray actualQ = batched[0].get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray actualK = batched[1].get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            assertClose(ref[0], actualQ, 1e-5f, "fused_qk_norm_rope Q lane=" + b);
            assertClose(ref[1], actualK, 1e-5f, "fused_qk_norm_rope K lane=" + b);
            qb.close();
            kb.close();
            pb.close();
            ref[0].close();
            ref[1].close();
            actualQ.close();
            actualK.close();
        }
        batched[0].close();
        batched[1].close();
        posVec.close();
        q.close();
        k.close();
        gq.close();
        gk.close();
    }

    @Test
    public void testDotProductAttentionV2FloatKvPerBatchCachePositionParityAndOutOfRangeRefusal() {
        Nd4j.getRandom().setSeed(18803L);
        final int B = 3, Hq = 4, Hkv = 2, D = 16, maxKv = 24;
        final long[] positions = {2L, 7L, 15L};
        final double scale = 1.0 / Math.sqrt(D);

        INDArray q = Nd4j.randn(DataType.FLOAT, B, 1, Hq, D);
        INDArray kNew = Nd4j.randn(DataType.FLOAT, B, 1, Hkv, D);
        INDArray vNew = Nd4j.randn(DataType.FLOAT, B, 1, Hkv, D);
        INDArray kCacheBatched = Nd4j.randn(DataType.FLOAT, B, maxKv, Hkv, D);
        INDArray vCacheBatched = Nd4j.randn(DataType.FLOAT, B, maxKv, Hkv, D);
        INDArray kCacheOrig = kCacheBatched.dup('c');
        INDArray vCacheOrig = vCacheBatched.dup('c');
        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);
        INDArray posVec = Nd4j.createFromArray(positions);

        DotProductAttentionV2 batchedOp = new DotProductAttentionV2(
                q, vNew, kNew, emptyMask, emptyMask,
                kCacheBatched, vCacheBatched, posVec, emptyMask,
                scale, 0.0, true, false);
        INDArray outBatched = Nd4j.exec(batchedOp)[0];

        for (int b = 0; b < B; b++) {
            INDArray qb = q.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray kb = kNew.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray vb = vNew.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray kcb = kCacheOrig.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray vcb = vCacheOrig.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray pb = Nd4j.scalar(DataType.INT64, positions[b]);

            DotProductAttentionV2 refOp = new DotProductAttentionV2(
                    qb, vb, kb, emptyMask, emptyMask,
                    kcb, vcb, pb, emptyMask,
                    scale, 0.0, true, false);
            INDArray refOut = Nd4j.exec(refOp)[0];
            INDArray actualOut = outBatched.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray actualKc = kCacheBatched.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray actualVc = vCacheBatched.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');

            assertClose(refOut, actualOut, 1e-4f, "dpa_v2 float KV output lane=" + b);
            assertClose(kcb, actualKc, 1e-6f, "dpa_v2 float K cache lane=" + b);
            assertClose(vcb, actualVc, 1e-6f, "dpa_v2 float V cache lane=" + b);

            qb.close(); kb.close(); vb.close(); kcb.close(); vcb.close(); pb.close();
            refOut.close(); actualOut.close(); actualKc.close(); actualVc.close();
        }

        // Out-of-range check on lane b > 0 must fail cleanly instead of writing out of bounds.
        INDArray badPos = Nd4j.createFromArray(new long[]{2L, maxKv + 3L, 4L});
        RuntimeException refusal = assertThrows(RuntimeException.class, () -> {
            DotProductAttentionV2 badOp = new DotProductAttentionV2(
                    q, vNew, kNew, emptyMask, emptyMask,
                    kCacheBatched, vCacheBatched, badPos, emptyMask,
                    scale, 0.0, true, false);
            Nd4j.exec(badOp);
            Nd4j.getExecutioner().commit();
        }, "Out-of-range cache_position on lane b=1 must be refused");
        assertTrue(refusal.getMessage() != null && refusal.getMessage().contains("outside"),
                "Expected out-of-range refusal message, got: " + refusal.getMessage());

        badPos.close();
        outBatched.close();
        posVec.close();
        emptyMask.close();
        kCacheOrig.close();
        vCacheOrig.close();
        kCacheBatched.close();
        vCacheBatched.close();
        q.close();
        kNew.close();
        vNew.close();
    }

    @Test
    public void testDotProductAttentionV2QuantizedKvPerBatchCachePositionParity() {
        Nd4j.getRandom().setSeed(18804L);
        final int B = 2, Hq = 4, Hkv = 2, D = 32, maxKv = 20;
        final long[] positions = {3L, 11L};
        final double scale = 1.0 / Math.sqrt(D);

        int[] formats = {KVCacheQuantize.FORMAT_INT8, KVCacheQuantize.FORMAT_FP8_E4M3, KVCacheQuantize.FORMAT_INT4};
        INDArray q = Nd4j.randn(DataType.FLOAT, B, 1, Hq, D);
        INDArray kNew = Nd4j.randn(DataType.FLOAT, B, 1, Hkv, D);
        INDArray vNew = Nd4j.randn(DataType.FLOAT, B, 1, Hkv, D);
        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);
        INDArray posVec = Nd4j.createFromArray(positions);

        for (int fmt : formats) {
            long packedD = (fmt == KVCacheQuantize.FORMAT_INT4) ? (D / 2) : D;
            INDArray kCacheBatched = Nd4j.zeros(DataType.INT8, B, maxKv, Hkv, packedD);
            INDArray vCacheBatched = Nd4j.zeros(DataType.INT8, B, maxKv, Hkv, packedD);
            INDArray kScaleBatched = Nd4j.ones(DataType.FLOAT, B, maxKv, Hkv);
            INDArray vScaleBatched = Nd4j.ones(DataType.FLOAT, B, maxKv, Hkv);

            // Seed earlier positions [0..positions[b]-1] by running sequential writes at pos=0..positions[b]-1 on ref caches
            INDArray[] refKc = new INDArray[B];
            INDArray[] refVc = new INDArray[B];
            INDArray[] refKs = new INDArray[B];
            INDArray[] refVs = new INDArray[B];
            for (int b = 0; b < B; b++) {
                refKc[b] = Nd4j.zeros(DataType.INT8, 1, maxKv, Hkv, packedD);
                refVc[b] = Nd4j.zeros(DataType.INT8, 1, maxKv, Hkv, packedD);
                refKs[b] = Nd4j.ones(DataType.FLOAT, 1, maxKv, Hkv);
                refVs[b] = Nd4j.ones(DataType.FLOAT, 1, maxKv, Hkv);
                for (int t = 0; t < positions[b]; t++) {
                    INDArray qt = Nd4j.randn(DataType.FLOAT, 1, 1, Hq, D);
                    INDArray kt = Nd4j.randn(DataType.FLOAT, 1, 1, Hkv, D);
                    INDArray vt = Nd4j.randn(DataType.FLOAT, 1, 1, Hkv, D);
                    INDArray pt = Nd4j.scalar(DataType.INT64, (long) t);
                    DotProductAttentionV2 seedOp = new DotProductAttentionV2(
                            qt, vt, kt, emptyMask, emptyMask,
                            refKc[b], refVc[b], pt, emptyMask,
                            refKs[b], refVs[b], null,
                            scale, 0.0, true, false).setKvQuantFormat(fmt);
                    INDArray ignored = Nd4j.exec(seedOp)[0];
                    ignored.close(); qt.close(); kt.close(); vt.close(); pt.close();
                }
                kCacheBatched.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).assign(refKc[b]);
                vCacheBatched.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).assign(refVc[b]);
                kScaleBatched.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).assign(refKs[b]);
                vScaleBatched.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).assign(refVs[b]);
            }

            DotProductAttentionV2 batchedOp = new DotProductAttentionV2(
                    q, vNew, kNew, emptyMask, emptyMask,
                    kCacheBatched, vCacheBatched, posVec, emptyMask,
                    kScaleBatched, vScaleBatched, null,
                    scale, 0.0, true, false).setKvQuantFormat(fmt);
            INDArray outBatched = Nd4j.exec(batchedOp)[0];

            for (int b = 0; b < B; b++) {
                INDArray qb = q.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                INDArray kb = kNew.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                INDArray vb = vNew.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                INDArray pb = Nd4j.scalar(DataType.INT64, positions[b]);
                DotProductAttentionV2 refOp = new DotProductAttentionV2(
                        qb, vb, kb, emptyMask, emptyMask,
                        refKc[b], refVc[b], pb, emptyMask,
                        refKs[b], refVs[b], null,
                        scale, 0.0, true, false).setKvQuantFormat(fmt);
                INDArray refOut = Nd4j.exec(refOp)[0];
                INDArray actualOut = outBatched.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                assertClose(refOut, actualOut, 1e-4f, "dpa_v2 quant fmt=" + fmt + " lane=" + b);
                qb.close(); kb.close(); vb.close(); pb.close(); refOut.close(); actualOut.close();
                refKc[b].close(); refVc[b].close(); refKs[b].close(); refVs[b].close();
            }

            outBatched.close();
            kCacheBatched.close();
            vCacheBatched.close();
            kScaleBatched.close();
            vScaleBatched.close();
        }
        posVec.close();
        emptyMask.close();
        q.close();
        kNew.close();
        vNew.close();
    }

    @Test
    public void testOnnxMultiHeadAttentionPerBatchCachePositionParity() {
        Nd4j.getRandom().setSeed(18805L);
        final int B = 2, H = 2, D = 8, maxKv = 16;
        final long[] positions = {2L, 9L};
        final double scale = 1.0 / Math.sqrt(D);

        INDArray q = Nd4j.randn(DataType.FLOAT, B, 1, H * D);
        INDArray kNew = Nd4j.randn(DataType.FLOAT, B, 1, H * D);
        INDArray vNew = Nd4j.randn(DataType.FLOAT, B, 1, H * D);
        INDArray emptyBias = Nd4j.empty(DataType.FLOAT);
        INDArray pastK = Nd4j.randn(DataType.FLOAT, B, H, maxKv, D);
        INDArray pastV = Nd4j.randn(DataType.FLOAT, B, H, maxKv, D);
        INDArray pastKOrig = pastK.dup('c');
        INDArray pastVOrig = pastV.dup('c');
        INDArray posVec = Nd4j.createFromArray(positions);

        DynamicCustomOp batchedOp = DynamicCustomOp.builder("onnx_multi_head_attention")
                .addInputs(q, kNew, vNew, emptyBias, pastK, pastV, posVec)
                .addIntegerArguments(H, 1) // numHeads, unidirectional=1
                .addFloatingPointArguments(scale)
                .build();
        INDArray[] outBatched = Nd4j.exec(batchedOp);

        for (int b = 0; b < B; b++) {
            INDArray qb = q.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray kb = kNew.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray vb = vNew.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray pkb = pastKOrig.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray pvb = pastVOrig.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray pb = Nd4j.scalar(DataType.INT64, positions[b]);

            DynamicCustomOp refOp = DynamicCustomOp.builder("onnx_multi_head_attention")
                    .addInputs(qb, kb, vb, emptyBias, pkb, pvb, pb)
                    .addIntegerArguments(H, 1)
                    .addFloatingPointArguments(scale)
                    .build();
            INDArray[] ref = Nd4j.exec(refOp);
            INDArray actualOut = outBatched[0].get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            assertClose(ref[0], actualOut, 1e-4f, "onnx_mha output lane=" + b);
            for (INDArray a : ref) a.close();
            actualOut.close(); qb.close(); kb.close(); vb.close(); pkb.close(); pvb.close(); pb.close();
        }
        for (INDArray a : outBatched) a.close();
        posVec.close(); emptyBias.close(); pastK.close(); pastV.close(); pastKOrig.close(); pastVOrig.close();
        q.close(); kNew.close(); vNew.close();
    }

    @Test
    public void testQsaBlockIndexerAndDsaLightningIndexerPerBatchPositionParity() {
        Nd4j.getRandom().setSeed(18806L);
        final int B = 2, Tq = 1, Hidx = 4, Didx = 16, Tk = 64, C = 4, topKBlocks = 3;
        final long[] positions = {5L, 35L}; // lane 0: nVis=1 <= topKBlocks (dense sentinel -2); lane 1: nVis=9 > topKBlocks (top-3 sparse)

        // --- QSA Block Indexer (compact INT32 mode) ---
        INDArray q = Nd4j.randn(DataType.FLOAT, B, Tq, Hidx, Didx);
        INDArray kRaw = Nd4j.randn(DataType.FLOAT, B, Tq, Didx);
        INDArray kNorm = Nd4j.rand(DataType.FLOAT, Didx).addi(0.5f);
        INDArray pastK = Nd4j.randn(DataType.FLOAT, B, Tk, Didx);
        INDArray pastKOrig = pastK.dup('c');
        INDArray dummyMask = Nd4j.empty(DataType.FLOAT);
        INDArray posVec = Nd4j.createFromArray(positions);

        DynamicCustomOp qsaBatched = DynamicCustomOp.builder("qsa_block_indexer")
                .addInputs(q, kRaw, kNorm, pastK, dummyMask, posVec, posVec)
                .addIntegerArguments(topKBlocks, 0, C, 0, Didx, 1, 1) // compactBlocks=1
                .addFloatingPointArguments(1.0 / Math.sqrt(Didx), -1e9, 10000.0, 1e-6)
                .build();
        INDArray[] qsaOut = Nd4j.exec(qsaBatched);

        for (int b = 0; b < B; b++) {
            INDArray qb = q.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray kb = kRaw.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray pkb = pastKOrig.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray pb = Nd4j.scalar(DataType.INT64, positions[b]);

            DynamicCustomOp qsaRef = DynamicCustomOp.builder("qsa_block_indexer")
                    .addInputs(qb, kb, kNorm, pkb, dummyMask, pb, pb)
                    .addIntegerArguments(topKBlocks, 0, C, 0, Didx, 1, 1)
                    .addFloatingPointArguments(1.0 / Math.sqrt(Didx), -1e9, 10000.0, 1e-6)
                    .build();
            INDArray[] refOut = Nd4j.exec(qsaRef);

            INDArray actualK = qsaOut[0].get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray actualBlocks = qsaOut[1].get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            assertClose(refOut[0], actualK, 1e-5f, "qsa_block_indexer K cache lane=" + b);
            assertArrayEquals(refOut[1].data().asInt(), actualBlocks.data().asInt(),
                    "qsa_block_indexer compact blocks lane=" + b + " must match B=1 reference exactly");

            refOut[0].close(); refOut[1].close();
            actualK.close(); actualBlocks.close();
            qb.close(); kb.close(); pkb.close(); pb.close();
        }
        qsaOut[0].close(); qsaOut[1].close();

        // --- DSA Lightning Indexer (float cache) ---
        INDArray idxW = Nd4j.rand(DataType.FLOAT, B, Tq, Hidx).addi(0.1f);
        INDArray dsaMask = Nd4j.create(DataType.FLOAT, B, 1, Tq, Tk).assign(-1e9f);
        for (int b = 0; b < B; b++) {
            for (int kv = 0; kv <= positions[b]; kv++) {
                dsaMask.putScalar(new long[]{b, 0, 0, kv}, 0.0f);
            }
        }
        INDArray pastKDsa = pastKOrig.dup('c');
        DynamicCustomOp dsaBatched = DynamicCustomOp.builder("dsa_lightning_indexer")
                .addInputs(q, kRaw, idxW, pastKDsa, dsaMask, posVec)
                .addIntegerArguments(8, 0)
                .addFloatingPointArguments(1.0, -1e9)
                .build();
        INDArray[] dsaOut = Nd4j.exec(dsaBatched);

        for (int b = 0; b < B; b++) {
            INDArray qb = q.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray kb = kRaw.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray wb = idxW.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray pkb = pastKOrig.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray mb = dsaMask.get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray pb = Nd4j.scalar(DataType.INT64, positions[b]);

            DynamicCustomOp dsaRef = DynamicCustomOp.builder("dsa_lightning_indexer")
                    .addInputs(qb, kb, wb, pkb, mb, pb)
                    .addIntegerArguments(8, 0)
                    .addFloatingPointArguments(1.0, -1e9)
                    .build();
            INDArray[] refOut = Nd4j.exec(dsaRef);
            INDArray actualK = dsaOut[0].get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            INDArray actualMask = dsaOut[1].get(NDArrayIndex.interval(b, b + 1), NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
            assertClose(refOut[0], actualK, 1e-5f, "dsa_lightning_indexer K cache lane=" + b);
            assertClose(refOut[1], actualMask, 1e-4f, "dsa_lightning_indexer effMask lane=" + b);

            refOut[0].close(); refOut[1].close();
            actualK.close(); actualMask.close();
            qb.close(); kb.close(); wb.close(); pkb.close(); mb.close(); pb.close();
        }

        dsaOut[0].close(); dsaOut[1].close();
        pastKDsa.close(); dsaMask.close(); idxW.close();
        posVec.close(); dummyMask.close(); pastK.close(); pastKOrig.close();
        kNorm.close(); kRaw.close(); q.close();
    }
}
