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
 * ({@code dflash_candidate_select}).
 *
 * <p>Inputs: {@code logits [B, E, V]}, {@code projHidden [B, E, R]},
 * {@code predCodebook [V, R]}, {@code succCodebook [V, R]}, {@code anchorIds [B]}.
 * Output: {@code selectedIds [B, E]} (INT64).</p>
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
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 5,
                "DFlashCandidateSelect requires 5 inputs (logits, projHidden, predCodebook, succCodebook, anchorIds)");
        return Collections.singletonList(DataType.INT64);
    }
}
