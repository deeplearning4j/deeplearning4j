/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.linalg.api.ops.impl.transforms.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * DFlash2 fused top-K unary candidate extraction + rank-R transition lattice greedy walk
 * ({@code dflash_candidate_select}), with optional MoHP token-1 MTP fusion and optional draft
 * vocabulary shortlist mapping.
 *
 * <p>Required inputs: {@code logits [B, E, V_logits]}, {@code projHidden [B, E, R]},
 * {@code predCodebook [V_full, R]}, {@code succCodebook [V_full, R]}, {@code anchorIds [B]}.
 * Optional inputs: {@code mtpLogits [B, 1, V_mtp]} or {@code [B, V_mtp]} (floating-point) for
 * MoHP token-1 log-prob fusion, and {@code vocabShortlist [V_logits]} (INT64/INT32) mapping
 * shortlist columns to full-vocabulary token IDs.
 * Output: {@code selectedIds [B, E]} (INT64 full-vocab token IDs).</p>
 */
public class DFlashCandidateSelect extends DynamicCustomOp {

    public DFlashCandidateSelect() {
    }

    public DFlashCandidateSelect(SameDiff sd,
                                 SDVariable logits,
                                 SDVariable projHidden,
                                 SDVariable predCodebook,
                                 SDVariable succCodebook,
                                 SDVariable anchorIds,
                                 int topK,
                                 double outputMultiplier,
                                 double softcap) {
        super(null, sd, new SDVariable[]{logits, projHidden, predCodebook, succCodebook, anchorIds});
        addIArgument(topK);
        addTArgument(outputMultiplier, softcap);
    }

    public DFlashCandidateSelect(SameDiff sd,
                                 SDVariable logits,
                                 SDVariable projHidden,
                                 SDVariable predCodebook,
                                 SDVariable succCodebook,
                                 SDVariable anchorIds,
                                 SDVariable mtpLogits,
                                 SDVariable vocabShortlist,
                                 int topK,
                                 int mtpExtraCandidates,
                                 double outputMultiplier,
                                 double softcap,
                                 double mtpWeight,
                                 double mohpSharpness) {
        super(null, sd, packVars(logits, projHidden, predCodebook, succCodebook, anchorIds, mtpLogits, vocabShortlist));
        addIArgument(topK, mtpExtraCandidates);
        addTArgument(outputMultiplier, softcap, mtpWeight, mohpSharpness);
    }

    public DFlashCandidateSelect(INDArray logits,
                                 INDArray projHidden,
                                 INDArray predCodebook,
                                 INDArray succCodebook,
                                 INDArray anchorIds,
                                 int topK,
                                 double outputMultiplier,
                                 double softcap) {
        super(null, new INDArray[]{logits, projHidden, predCodebook, succCodebook, anchorIds}, null);
        addIArgument(topK);
        addTArgument(outputMultiplier, softcap);
    }

    public DFlashCandidateSelect(INDArray logits,
                                 INDArray projHidden,
                                 INDArray predCodebook,
                                 INDArray succCodebook,
                                 INDArray anchorIds,
                                 INDArray mtpLogits,
                                 INDArray vocabShortlist,
                                 int topK,
                                 int mtpExtraCandidates,
                                 double outputMultiplier,
                                 double softcap,
                                 double mtpWeight,
                                 double mohpSharpness) {
        super(null, packArrays(logits, projHidden, predCodebook, succCodebook, anchorIds, mtpLogits, vocabShortlist), null);
        addIArgument(topK, mtpExtraCandidates);
        addTArgument(outputMultiplier, softcap, mtpWeight, mohpSharpness);
    }

    private static SDVariable[] packVars(SDVariable logits, SDVariable projHidden, SDVariable predCodebook,
                                         SDVariable succCodebook, SDVariable anchorIds,
                                         SDVariable mtpLogits, SDVariable vocabShortlist) {
        int count = 5 + (mtpLogits != null ? 1 : 0) + (vocabShortlist != null ? 1 : 0);
        SDVariable[] out = new SDVariable[count];
        out[0] = logits;
        out[1] = projHidden;
        out[2] = predCodebook;
        out[3] = succCodebook;
        out[4] = anchorIds;
        int idx = 5;
        if (mtpLogits != null) out[idx++] = mtpLogits;
        if (vocabShortlist != null) out[idx] = vocabShortlist;
        return out;
    }

    private static INDArray[] packArrays(INDArray logits, INDArray projHidden, INDArray predCodebook,
                                         INDArray succCodebook, INDArray anchorIds,
                                         INDArray mtpLogits, INDArray vocabShortlist) {
        int count = 5 + (mtpLogits != null ? 1 : 0) + (vocabShortlist != null ? 1 : 0);
        INDArray[] out = new INDArray[count];
        out[0] = logits;
        out[1] = projHidden;
        out[2] = predCodebook;
        out[3] = succCodebook;
        out[4] = anchorIds;
        int idx = 5;
        if (mtpLogits != null) out[idx++] = mtpLogits;
        if (vocabShortlist != null) out[idx] = vocabShortlist;
        return out;
    }

    @Override
    public String opName() {
        return "dflash_candidate_select";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() >= 5 && inputDataTypes.size() <= 7,
                "DFlashCandidateSelect requires 5 to 7 inputs (logits, projHidden, predCodebook, succCodebook, anchorIds[, mtpLogits][, vocabShortlist])");
        return Collections.singletonList(DataType.INT64);
    }
}
