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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.ggml.architecture.DFlash2GraphBuilder;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DFlashCandidateSelect;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * End-to-end GPU + Java validation for NAPKIN-inspired prefill & shortlist upgrades:
 * <ol>
 *   <li>16-row L2-banded {@code qsa_block_indexer} prefill scorer (FP32 &amp; FP16, B=1 and B=2).</li>
 *   <li>Batched 16-step multi-warp pre-staging in {@code gated_delta_rule} split-register kernel (L=16, 24, 48).</li>
 *   <li>{@link DFlash2VocabShortlistBuilder} calibration, {@code .i32le}/{@code .txt} I/O, and
 *       non-contiguous frequency-sorted shortlist rewrite on quantized Q8_0 {@link GgmlQMatMul}.</li>
 * </ol>
 */
class NapkinPrefillAndShortlistTest {

    @Test
    @DisplayName("Track 2: 16-row L2-banded qsa_block_indexer matches exact reference on FP32 and FP16 prefill")
    void testQsaBanded16PrefillParity() {
        verifyQsaBanded16(DataType.FLOAT, 1, 48, 512, 32, 4, 240L);
        verifyQsaBanded16(DataType.HALF, 1, 32, 512, 32, 4, 300L);
        verifyQsaBanded16(DataType.FLOAT, 2, 24, 384, 24, 4, 160L);
    }

    private void verifyQsaBanded16(DataType qType, int B, int Tq, int Tk, int topKBlocks, int C, long posOffset) {
        final int Hidx = 4;
        final int Didx = 128;
        final int nBlocks = Tk / C;
        final double scale = 1.0 / Math.sqrt(Didx);
        Nd4j.getRandom().setSeed(20270101L + Tq + (qType == DataType.HALF ? 7 : 0));

        INDArray qF32 = Nd4j.randn(DataType.FLOAT, B, Tq, Hidx, Didx);
        INDArray q = (qType == DataType.FLOAT) ? qF32 : qF32.castTo(qType);
        INDArray kRaw = Nd4j.randn(DataType.FLOAT, B, Tq, Didx);
        INDArray kNorm = Nd4j.rand(DataType.FLOAT, Didx).addi(0.5f);
        INDArray pastK = Nd4j.randn(DataType.FLOAT, B, Tk, Didx);
        INDArray dummyMask = Nd4j.empty(DataType.FLOAT);
        INDArray pos = Nd4j.scalar(DataType.INT64, posOffset);

        DynamicCustomOp op = DynamicCustomOp.builder("qsa_block_indexer")
                .addInputs(q, kRaw, kNorm, pastK, dummyMask, pos, pos)
                .addIntegerArguments(topKBlocks, 0, C, -1, 0, 1, 1) // ropeType=-1 (no RoPE), rotaryDim=0, hasKNorm=1, compactBlocks=1
                .addFloatingPointArguments(scale, -1e9, 10000.0, 1e-6)
                .build();
        INDArray[] outs = Nd4j.exec(op);
        try {
            INDArray updatedK = outs[0];
            INDArray compactOut = outs[1];
            assertArrayEquals(new long[]{B, Tq, topKBlocks}, compactOut.shape());

            // Exact host reference matching qsaPoolNormRope + qsaChunkScore + ascending topK
            float[] kHost = updatedK.castTo(DataType.FLOAT).data().asFloat();
            float[] qHost = q.castTo(DataType.FLOAT).data().asFloat();
            float[] wHost = kNorm.data().asFloat();
            int[] gpuBlocks = compactOut.data().asInt();

            for (int b = 0; b < B; b++) {
                float[][] kPool = new float[nBlocks][Didx];
                for (int blk = 0; blk < nBlocks; blk++) {
                    double ss = 0.0;
                    for (int d = 0; d < Didx; d++) {
                        float acc = 0.0f;
                        for (int c = 0; c < C; c++) {
                            int t = blk * C + c;
                            acc += kHost[(b * Tk + t) * Didx + d];
                        }
                        float avg = acc / C;
                        kPool[blk][d] = avg;
                        ss += (double) avg * avg;
                    }
                    float invRms = (float) (1.0 / Math.sqrt(ss / Didx + 1e-6));
                    for (int d = 0; d < Didx; d++) {
                        kPool[blk][d] = kPool[blk][d] * invRms * wHost[d];
                    }
                }

                for (int tq = 0; tq < Tq; tq++) {
                    long qPos = posOffset + tq;
                    int nVis = (int) Math.min(nBlocks, (qPos + 1) / C);
                    int outBase = (b * Tq + tq) * topKBlocks;
                    if (nVis <= topKBlocks) {
                        assertEquals(-2, gpuBlocks[outBase],
                                "Expected dense sentinel -2 at b=" + b + " tq=" + tq);
                        continue;
                    }
                    float[] scores = new float[nVis];
                    Integer[] idx = new Integer[nVis];
                    for (int blk = 0; blk < nVis; blk++) {
                        float sum = 0.0f;
                        for (int h = 0; h < Hidx; h++) {
                            float dot = 0.0f;
                            int qBase = ((b * Tq + tq) * Hidx + h) * Didx;
                            for (int d = 0; d < Didx; d++) {
                                dot += qHost[qBase + d] * kPool[blk][d];
                            }
                            if (dot > 0.0f) sum += dot;
                        }
                        scores[blk] = (float) (sum * scale);
                        idx[blk] = blk;
                    }
                    Arrays.sort(idx, (i1, i2) -> {
                        int cmp = Float.compare(scores[i2], scores[i1]);
                        return cmp != 0 ? cmp : Integer.compare(i1, i2);
                    });
                    int[] expTop = new int[topKBlocks];
                    for (int k = 0; k < topKBlocks; k++) expTop[k] = idx[k];
                    Arrays.sort(expTop);

                    int[] gotTop = Arrays.copyOfRange(gpuBlocks, outBase, outBase + topKBlocks);
                    assertArrayEquals(expTop, gotTop,
                            "qsa_block_indexer banded16 mismatch (dtype=" + qType + ", b=" + b + ", tq=" + tq + ")");
                }
            }
        } finally {
            for (INDArray a : outs) a.close();
            if (q != qF32) q.close();
            qF32.close();
            kRaw.close();
            kNorm.close();
            pastK.close();
            dummyMask.close();
            pos.close();
        }
    }

    @Test
    @DisplayName("Track 3: gated_delta_rule batched 16-step pre-staging matches step-by-step L=1 recurrence (L=16, 24, 48)")
    void testGatedDeltaRuleBatchedPrestageParity() {
        verifyGdnBatchedPrestage(DataType.FLOAT, 16, 1e-4f);
        verifyGdnBatchedPrestage(DataType.FLOAT, 24, 1e-4f);
        verifyGdnBatchedPrestage(DataType.FLOAT, 48, 2e-4f);
        verifyGdnBatchedPrestage(DataType.BFLOAT16, 24, 1.5e-2f);
    }

    private void verifyGdnBatchedPrestage(DataType dt, int L, float tol) {
        final int B = 1, H = 4, Dk = 128, Dv = 128;
        Nd4j.getRandom().setSeed(99100L + L + (dt == DataType.BFLOAT16 ? 13 : 0));

        INDArray q = Nd4j.randn(DataType.FLOAT, B, L, H, Dk).mul(0.25f).castTo(dt);
        INDArray k = Nd4j.randn(DataType.FLOAT, B, L, H, Dk).mul(0.25f).castTo(dt);
        INDArray v = Nd4j.randn(DataType.FLOAT, B, L, H, Dv).mul(0.25f).castTo(dt);
        INDArray beta = Nd4j.rand(DataType.FLOAT, B, L, H).mul(0.5f).addi(0.1f).castTo(dt);
        INDArray gate = Nd4j.rand(DataType.FLOAT, B, L, H).mul(-0.4f).subi(0.05f).castTo(dt);
        INDArray state0 = Nd4j.randn(DataType.FLOAT, B, H, Dk, Dv).mul(0.1f).castTo(dt);

        // Multi-step call hitting gatedDeltaRuleSplitRegKernel with batchedPrestage (L in [16..48] < GDN_CHUNK=64)
        DynamicCustomOp multiOp = DynamicCustomOp.builder("gated_delta_rule")
                .addInputs(q, k, v, beta, gate, state0)
                .addFloatingPointArguments(1e-6)
                .build();
        INDArray[] multiOut = Nd4j.exec(multiOp);

        // Step-by-step L=1 reference
        INDArray curState = state0.dup('c');
        INDArray refOut = Nd4j.createUninitialized(dt, B, L, H, Dv);
        try {
            for (int t = 0; t < L; t++) {
                INDArray qt = q.get(NDArrayIndex.all(), NDArrayIndex.interval(t, t + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                INDArray kt = k.get(NDArrayIndex.all(), NDArrayIndex.interval(t, t + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                INDArray vt = v.get(NDArrayIndex.all(), NDArrayIndex.interval(t, t + 1), NDArrayIndex.all(), NDArrayIndex.all()).dup('c');
                INDArray bt = beta.get(NDArrayIndex.all(), NDArrayIndex.interval(t, t + 1), NDArrayIndex.all()).dup('c');
                INDArray gt = gate.get(NDArrayIndex.all(), NDArrayIndex.interval(t, t + 1), NDArrayIndex.all()).dup('c');

                DynamicCustomOp stepOp = DynamicCustomOp.builder("gated_delta_rule")
                        .addInputs(qt, kt, vt, bt, gt, curState)
                        .addFloatingPointArguments(1e-6)
                        .build();
                INDArray[] stepOut = Nd4j.exec(stepOp);
                refOut.put(new org.nd4j.linalg.indexing.INDArrayIndex[]{
                        NDArrayIndex.all(), NDArrayIndex.interval(t, t + 1), NDArrayIndex.all(), NDArrayIndex.all()
                }, stepOut[0]);
                curState.close();
                curState = stepOut[1];
                stepOut[0].close();
                qt.close(); kt.close(); vt.close(); bt.close(); gt.close();
            }

            float[] gotO = multiOut[0].castTo(DataType.FLOAT).data().asFloat();
            float[] expO = refOut.castTo(DataType.FLOAT).data().asFloat();
            float maxOutErr = 0.0f;
            for (int i = 0; i < gotO.length; i++) {
                maxOutErr = Math.max(maxOutErr, Math.abs(gotO[i] - expO[i]));
            }
            float[] gotS = multiOut[1].castTo(DataType.FLOAT).data().asFloat();
            float[] expS = curState.castTo(DataType.FLOAT).data().asFloat();
            float maxStateErr = 0.0f;
            for (int i = 0; i < gotS.length; i++) {
                maxStateErr = Math.max(maxStateErr, Math.abs(gotS[i] - expS[i]));
            }
            assertTrue(maxOutErr <= tol,
                    "GDN batchedPrestage output maxErr=" + maxOutErr + " > tol=" + tol + " (dt=" + dt + ", L=" + L + ")");
            assertTrue(maxStateErr <= tol,
                    "GDN batchedPrestage state maxErr=" + maxStateErr + " > tol=" + tol + " (dt=" + dt + ", L=" + L + ")");
        } finally {
            for (INDArray a : multiOut) a.close();
            curState.close();
            refOut.close();
            q.close(); k.close(); v.close(); beta.close(); gate.close(); state0.close();
        }
    }

    @Test
    @DisplayName("Track 4: DFlash2VocabShortlistBuilder calibration, .i32le I/O, and non-contiguous quantized Q8_0 rewrite")
    void testVocabShortlistBuilderAndQuantizedNonContiguousRewrite(@TempDir Path tempDir) throws Exception {
        int fullV = 128, shortV = 32, D = 64, E = 3, R = 8;

        // 1. Calibrate frequency-ranked shortlist with pinned specials + deterministic tie-breaking
        DFlash2VocabShortlistBuilder builder = new DFlash2VocabShortlistBuilder(fullV)
                .pinTokenId(1)
                .pinTokenId(2);
        // Make high token IDs (120, 99, 77, 55) the hottest tokens so shortlist is genuinely non-contiguous!
        for (int i = 0; i < 40; i++) builder.observeIds(new int[]{120, 99, 77});
        for (int i = 0; i < 20; i++) builder.observeIds(new int[]{55, 110, 88, 66});
        for (int i = 0; i < 5; i++) builder.observeIds(new int[]{10, 20, 30, 40, 50, 60});

        // Fail-loud when allowStructuralBackfill=false and observed < shortV
        assertThrows(IllegalStateException.class, () -> builder.build(shortV, false));

        DFlash2VocabShortlistBuilder.ShortlistResult res = builder.build(shortV, true);
        assertEquals(shortV, res.size());
        assertEquals(13, res.getObservedUniqueTokens());
        assertTrue(res.getStructuralBackfillCount() > 0);

        long[] ids = res.getVocabIds();
        // Pinned specials come first in ascending order, then hottest tokens sorted by freq desc / ID asc
        assertEquals(1L, ids[0]);
        assertEquals(2L, ids[1]);
        assertEquals(77L, ids[2]);  // freq 40, smallest ID among {77, 99, 120}
        assertEquals(99L, ids[3]);
        assertEquals(120L, ids[4]);
        assertEquals(55L, ids[5]);  // freq 20, smallest ID among {55, 66, 88, 110}

        // 2. Binary .i32le (NAPKIN-compatible) & .txt roundtrip + SHA-256 stability
        Path binPath = tempDir.resolve("ids.i32le");
        Path txtPath = tempDir.resolve("ids.txt");
        DFlash2VocabShortlistBuilder.writeInt32Le(binPath, ids);
        DFlash2VocabShortlistBuilder.writeTextIds(txtPath, ids);
        assertEquals(shortV * 4L, Files.size(binPath));
        assertArrayEquals(ids, DFlash2VocabShortlistBuilder.loadIds(binPath));
        assertArrayEquals(ids, DFlash2VocabShortlistBuilder.loadIds(txtPath));
        assertEquals(res.getSha256(), DFlash2VocabShortlistBuilder.sha256OfInt32Le(DFlash2VocabShortlistBuilder.loadIds(binPath)));

        // 3. Apply non-contiguous calibrated shortlist via nd4j.dflash2.vocabShortlistPath to Q8_0 GgmlQMatMul draft head!
        Nd4j.getRandom().setSeed(20270102L);
        INDArray hidden = Nd4j.randn(DataType.FLOAT, 1, E, D);
        INDArray lmW = Nd4j.randn(DataType.FLOAT, fullV, D).mul(0.05f);
        // Plant huge directional alignment on token 120 (at shortlist index 4, OUTSIDE [0, shortV)!)
        INDArray h0 = hidden.get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.all());
        INDArray h1 = hidden.get(NDArrayIndex.point(0), NDArrayIndex.point(1), NDArrayIndex.all());
        INDArray h2 = hidden.get(NDArrayIndex.point(0), NDArrayIndex.point(2), NDArrayIndex.all());
        lmW.putRow(120, h0.mul(2.0f));
        lmW.putRow(99, h1.mul(2.0f));
        lmW.putRow(77, h2.mul(2.0f));

        INDArray q8W = MtpDraftLmHeadQuantizer.quantizeDenseToQ8_0(lmW);
        SameDiff sdQ = SameDiff.create();
        SDVariable tailQ = sdQ.placeHolder("dflash_tail_hidden", DataType.FLOAT, 1, E, D);
        SDVariable anchorQ = sdQ.placeHolder("dflash_anchor_id", DataType.INT64, 1);
        SDVariable q8Var = sdQ.var("q8_lm_head", q8W);
        SDVariable qLogits = new GgmlQMatMul(sdQ, tailQ, q8Var, GgmlQMatMul.GGML_QUANT_Q8_0,
                fullV, D, GGMLDequantize.outputCode(DataType.FLOAT))
                .outputVariable().rename(DFlash2GraphBuilder.DFLASH_DRAFT_LOGITS_NAME);
        SDVariable projQ = sdQ.constant("dflash_selector_proj", Nd4j.zeros(DataType.FLOAT, 1, E, R));
        SDVariable predQ = sdQ.var("dflash.candidate_selector.predecessor_codebook", Nd4j.zeros(DataType.FLOAT, fullV, R));
        SDVariable succQ = sdQ.var("dflash.candidate_selector.successor_codebook", Nd4j.zeros(DataType.FLOAT, fullV, R));
        SDVariable idsQ = new DFlashCandidateSelect(sdQ, qLogits, projQ, predQ, succQ, anchorQ, 8, 1.0, 0.0)
                .outputVariable();
        sdQ.updateVariableNameAndReference(idsQ, DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT);

        String prevProp = System.getProperty(DFlash2SessionState.VOCAB_SHORTLIST_PATH_PROP);
        System.setProperty(DFlash2SessionState.VOCAB_SHORTLIST_PATH_PROP, binPath.toAbsolutePath().toString());
        try {
            assertTrue(DFlash2SessionState.maybeApplyVocabShortlist(sdQ),
                    "Non-contiguous calibrated shortlist must rewrite quantized GgmlQMatMul draft head");
        } finally {
            if (prevProp == null) System.clearProperty(DFlash2SessionState.VOCAB_SHORTLIST_PATH_PROP);
            else System.setProperty(DFlash2SessionState.VOCAB_SHORTLIST_PATH_PROP, prevProp);
        }

        SameDiffOp qProducer = sdQ.getOps().get(
                sdQ.getVariables().get(DFlash2GraphBuilder.DFLASH_DRAFT_LOGITS_NAME).getOutputOfOp());
        assertInstanceOf(GgmlQMatMul.class, qProducer.getOp());
        assertEquals(shortV, ((GgmlQMatMul) qProducer.getOp()).getIArgument(1));

        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("dflash_tail_hidden", hidden);
        feed.put("dflash_anchor_id", Nd4j.createFromArray(new long[]{1L}));
        Map<String, INDArray> out = sdQ.output(feed, DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT);
        INDArray pickedArr = out.get(DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT);
        try {
            long[] picked = pickedArr.data().asLong();
            // Full-vocab token IDs (120, 99, 77) recovered from compressed 32-row quantized LM-head!
            assertArrayEquals(new long[]{120L, 99L, 77L}, picked,
                    "Quantized non-contiguous shortlist must map shortlist rows back to exact full-vocab IDs");
        } finally {
            pickedArr.close();
            hidden.close();
            lmW.close();
            q8W.close();
            feed.get("dflash_anchor_id").close();
        }
    }
}
