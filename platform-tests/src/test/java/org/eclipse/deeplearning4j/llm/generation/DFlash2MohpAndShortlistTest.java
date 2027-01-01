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
import org.nd4j.ggml.architecture.DFlash2GraphBuilder;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DFlashCandidateSelect;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies MoHP (MTP + DFlash2 token-1 fusion) and DFlash2 draft vocabulary shortlist remapping
 * across {@link DFlashCandidateSelect} (CPU & CUDA) and {@link DFlash2GraphBuilder} on-load rewriters.
 */
@DisplayName("DFlash2 MoHP token-1 fusion & draft vocabulary shortlist")
public class DFlash2MohpAndShortlistTest {

    @BeforeEach
    void seed() {
        Nd4j.getRandom().setSeed(4242L);
    }

    @AfterEach
    void clearProps() {
        System.clearProperty(DFlash2GraphBuilder.MOHP_SYS_PROP);
        System.clearProperty(DFlash2GraphBuilder.MOHP_WEIGHT_PROP);
        System.clearProperty(DFlash2GraphBuilder.MOHP_SHARPNESS_PROP);
        System.clearProperty(DFlash2GraphBuilder.MOHP_EXTRA_PROP);
        System.clearProperty(DFlash2GraphBuilder.VOCAB_SHORTLIST_PROP);
    }

    @Test
    @DisplayName("MoHP with weight=0 matches 5-input baseline exactly")
    void mohpZeroWeightMatchesBaseline() {
        int B = 2, E = 4, V = 64, R = 8, topK = 8;
        INDArray logits = Nd4j.randn(DataType.FLOAT, B, E, V);
        INDArray projH = Nd4j.randn(DataType.FLOAT, B, E, R).mul(0.2f);
        INDArray predCb = Nd4j.randn(DataType.FLOAT, V, R).mul(0.2f);
        INDArray succCb = Nd4j.randn(DataType.FLOAT, V, R).mul(0.2f);
        INDArray anchors = Nd4j.createFromArray(new long[]{3L, 17L});
        INDArray mtpLogits = Nd4j.randn(DataType.FLOAT, B, 1, V).mul(5.0f);

        INDArray baseOut = Nd4j.exec(new DFlashCandidateSelect(
                logits, projH, predCb, succCb, anchors, topK, 1.0, 0.0))[0];
        INDArray zeroOut = Nd4j.exec(new DFlashCandidateSelect(
                logits, projH, predCb, succCb, anchors, mtpLogits, null,
                topK, 2, 1.0, 0.0, 0.0, 1.75))[0];
        try {
            assertArrayEquals(baseOut.data().asLong(), zeroOut.data().asLong());
        } finally {
            baseOut.close();
            zeroOut.close();
            logits.close();
            projH.close();
            predCb.close();
            succCb.close();
            anchors.close();
            mtpLogits.close();
        }
    }

    @Test
    @DisplayName("MoHP token-1 fusion boosts agreement and promotes MTP-only candidates into top-K pool")
    void mohpAgreementBoostAndMtpOnlyPromotion() {
        int B = 1, E = 3, V = 32, R = 4, topK = 4;
        INDArray logits = Nd4j.zeros(DataType.FLOAT, B, E, V).sub(5.0f);
        // Position 0: DFlash2 slightly prefers token 5 (4.2) over token 12 (4.0); token 25 is outside top-4 (-5.0)
        logits.putScalar(new long[]{0, 0, 5}, 4.2f);
        logits.putScalar(new long[]{0, 0, 12}, 4.0f);
        logits.putScalar(new long[]{0, 0, 2}, 1.0f);
        logits.putScalar(new long[]{0, 0, 3}, 0.5f);
        // Position 1 & 2: clear peaks at 7 and 9
        logits.putScalar(new long[]{0, 1, 7}, 6.0f);
        logits.putScalar(new long[]{0, 2, 9}, 6.0f);

        // Zero transition lattice so unary scores decide cleanly
        INDArray projH = Nd4j.zeros(DataType.FLOAT, B, E, R);
        INDArray predCb = Nd4j.zeros(DataType.FLOAT, V, R);
        INDArray succCb = Nd4j.zeros(DataType.FLOAT, V, R);
        INDArray anchors = Nd4j.createFromArray(new long[]{1L});

        // Case A: MTP strongly favors token 12 (already in DFlash2 top-4) over token 5 -> MoHP picks 12
        INDArray mtpAgree = Nd4j.zeros(DataType.FLOAT, B, 1, V).sub(5.0f);
        mtpAgree.putScalar(new long[]{0, 0, 12}, 9.0f);
        mtpAgree.putScalar(new long[]{0, 0, 5}, 0.0f);

        // Case B: MTP puts huge mass on token 25 (OUTSIDE DFlash2 top-4) with high MTP weight -> promoted & selected!
        INDArray mtpPromote = Nd4j.zeros(DataType.FLOAT, B, 1, V).sub(5.0f);
        mtpPromote.putScalar(new long[]{0, 0, 25}, 15.0f);

        INDArray baseOut = Nd4j.exec(new DFlashCandidateSelect(
                logits, projH, predCb, succCb, anchors, topK, 1.0, 0.0))[0];
        INDArray agreeOut = Nd4j.exec(new DFlashCandidateSelect(
                logits, projH, predCb, succCb, anchors, mtpAgree, null,
                topK, 2, 1.0, 0.0, 0.30, 1.75))[0];
        INDArray promoteOut = Nd4j.exec(new DFlashCandidateSelect(
                logits, projH, predCb, succCb, anchors, mtpPromote, null,
                topK, 2, 1.0, 0.0, 0.85, 1.75))[0];
        try {
            long[] base = baseOut.data().asLong();
            long[] agree = agreeOut.data().asLong();
            long[] promoted = promoteOut.data().asLong();

            assertArrayEquals(new long[]{5L, 7L, 9L}, base, "Baseline DFlash2 should pick token 5 at pos 0");
            assertArrayEquals(new long[]{12L, 7L, 9L}, agree, "MoHP agreement should flip pos 0 to token 12");
            assertArrayEquals(new long[]{25L, 7L, 9L}, promoted, "MoHP should promote MTP-only token 25 into pos 0 pool");
        } finally {
            baseOut.close();
            agreeOut.close();
            promoteOut.close();
            logits.close();
            projH.close();
            predCb.close();
            succCb.close();
            anchors.close();
            mtpAgree.close();
            mtpPromote.close();
        }
    }

    @Test
    @DisplayName("Draft vocabulary shortlist remaps shortlist columns to full vocab IDs and full codebooks")
    void vocabShortlistRemapsToFullVocab() {
        int B = 1, E = 3, VFull = 256, R = 8, topK = 4;
        long[] shortlistIds = new long[]{10L, 42L, 99L, 137L, 200L, 250L};
        int VShort = shortlistIds.length;

        INDArray shortLogits = Nd4j.zeros(DataType.FLOAT, B, E, VShort).sub(4.0f);
        shortLogits.putScalar(new long[]{0, 0, 2}, 8.0f); // maps to token 99
        shortLogits.putScalar(new long[]{0, 1, 5}, 7.0f); // maps to token 250
        shortLogits.putScalar(new long[]{0, 2, 1}, 6.0f); // maps to token 42

        INDArray projH = Nd4j.ones(DataType.FLOAT, B, E, R).mul(0.05f);
        INDArray predCb = Nd4j.zeros(DataType.FLOAT, VFull, R);
        INDArray succCb = Nd4j.zeros(DataType.FLOAT, VFull, R);
        // Add small transition bonus for 99 -> 250 -> 42 in FULL vocab space
        predCb.getRow(99).assign(1.0f);
        succCb.getRow(250).assign(1.0f);
        INDArray anchors = Nd4j.createFromArray(new long[]{10L});
        INDArray shortlist = Nd4j.createFromArray(shortlistIds);

        INDArray out = Nd4j.exec(new DFlashCandidateSelect(
                shortLogits, projH, predCb, succCb, anchors, null, shortlist,
                topK, 2, 1.0, 0.0, 0.0, 1.0))[0];
        try {
            assertArrayEquals(new long[]{99L, 250L, 42L}, out.data().asLong());
        } finally {
            out.close();
            shortLogits.close();
            projH.close();
            predCb.close();
            succCb.close();
            anchors.close();
            shortlist.close();
        }
    }

    @Test
    @DisplayName("DFlash2GraphBuilder on-load shortlist + MoHP rewriters work on dense and GGML draft heads")
    void onLoadGraphRewritersWorkOnDenseAndGgmlHeads() {
        int fullV = 128, shortV = 32, D = 64, E = 3, R = 8;

        // 1. Dense Mmul draft head + bundled mtp_logits
        SameDiff sd = SameDiff.create();
        SDVariable tailH = sd.placeHolder("dflash_tail_hidden", DataType.FLOAT, 1, E, D);
        SDVariable anchor = sd.placeHolder("dflash_anchor_id", DataType.INT64, 1);
        INDArray lmW = Nd4j.randn(DataType.FLOAT, fullV, D).mul(0.2f);
        SDVariable lmWVar = sd.var("lm_head.weight", lmW);
        SDVariable draftLogits = new Mmul(sd, tailH, lmWVar,
                MMulTranspose.builder().transposeB(true).build(), Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                .outputVariable().rename(DFlash2GraphBuilder.DFLASH_DRAFT_LOGITS_NAME);
        SDVariable projH = sd.constant("dflash_selector_proj", Nd4j.zeros(DataType.FLOAT, 1, E, R));
        SDVariable predCb = sd.var("dflash.candidate_selector.predecessor_codebook", Nd4j.zeros(DataType.FLOAT, fullV, R));
        SDVariable succCb = sd.var("dflash.candidate_selector.successor_codebook", Nd4j.zeros(DataType.FLOAT, fullV, R));
        SDVariable draftIds = new DFlashCandidateSelect(sd, draftLogits, projH, predCb, succCb, anchor, 8, 1.0, 0.0)
                .outputVariable();
        sd.updateVariableNameAndReference(draftIds, DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT);
        // Simulate bundled MTP branch output existing on the same decoder graph
        sd.placeHolder("mtp_logits", DataType.FLOAT, 1, 1, fullV);

        assertTrue(DFlash2GraphBuilder.applyVocabShortlist(sd, shortV));
        assertTrue(DFlash2GraphBuilder.attachMohp(sd, 0.30, 1.75, 2));
        assertTrue(sd.hasVariable(DFlash2GraphBuilder.DFLASH_VOCAB_SHORTLIST_VAR));
        assertTrue(sd.hasVariable(DFlash2GraphBuilder.DFLASH_MTP_LOGITS_IN));

        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("dflash_tail_hidden", Nd4j.randn(DataType.FLOAT, 1, E, D));
        feed.put("dflash_anchor_id", Nd4j.createFromArray(new long[]{5L}));
        INDArray mtpIn = Nd4j.zeros(DataType.FLOAT, 1, 1, fullV).sub(5.0f);
        mtpIn.putScalar(new long[]{0, 0, 100}, 20.0f); // outside 32-token shortlist, promoted by MoHP!
        feed.put(DFlash2GraphBuilder.DFLASH_MTP_LOGITS_IN, mtpIn);

        Map<String, INDArray> outMap = sd.output(feed, DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT);
        INDArray ids = outMap.get(DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT);
        try {
            assertArrayEquals(new long[]{1, E}, ids.shape());
            long[] picked = ids.data().asLong();
            // Position 1..E-1 come from shortlist [0, shortV)
            for (int e = 1; e < E; e++) {
                assertTrue(picked[e] >= 0 && picked[e] < shortV, "Pos " + e + " should be in shortlist, got " + picked[e]);
            }
        } finally {
            ids.close();
            for (INDArray a : feed.values()) a.close();
        }

        // 2. GGML Q8_0 draft head shortlist rewrite
        SameDiff sdQ = SameDiff.create();
        SDVariable tailQ = sdQ.placeHolder("dflash_tail_hidden", DataType.FLOAT, 1, E, D);
        SDVariable anchorQ = sdQ.placeHolder("dflash_anchor_id", DataType.INT64, 1);
        INDArray q8W = MtpDraftLmHeadQuantizer.quantizeDenseToQ8_0(lmW);
        SDVariable q8Var = sdQ.var("q8_lm_head", q8W);
        SDVariable qLogits = new GgmlQMatMul(sdQ, tailQ, q8Var, GgmlQMatMul.GGML_QUANT_Q8_0, fullV, D, GGMLDequantize.outputCode(DataType.FLOAT))
                .outputVariable().rename(DFlash2GraphBuilder.DFLASH_DRAFT_LOGITS_NAME);
        SDVariable projQ = sdQ.constant("dflash_selector_proj", Nd4j.zeros(DataType.FLOAT, 1, E, R));
        SDVariable predQ = sdQ.var("dflash.candidate_selector.predecessor_codebook", Nd4j.zeros(DataType.FLOAT, fullV, R));
        SDVariable succQ = sdQ.var("dflash.candidate_selector.successor_codebook", Nd4j.zeros(DataType.FLOAT, fullV, R));
        SDVariable idsQ = new DFlashCandidateSelect(sdQ, qLogits, projQ, predQ, succQ, anchorQ, 8, 1.0, 0.0)
                .outputVariable();
        sdQ.updateVariableNameAndReference(idsQ, DFlash2GraphBuilder.DFLASH_DRAFT_IDS_OUT);

        assertTrue(DFlash2GraphBuilder.applyVocabShortlist(sdQ, shortV));
        SameDiffOp qProducer = sdQ.getOps().get(sdQ.getVariables().get(DFlash2GraphBuilder.DFLASH_DRAFT_LOGITS_NAME).getOutputOfOp());
        assertInstanceOf(GgmlQMatMul.class, qProducer.getOp());
        assertEquals(shortV, ((GgmlQMatMul) qProducer.getOp()).getIArgument(1));
    }
}
