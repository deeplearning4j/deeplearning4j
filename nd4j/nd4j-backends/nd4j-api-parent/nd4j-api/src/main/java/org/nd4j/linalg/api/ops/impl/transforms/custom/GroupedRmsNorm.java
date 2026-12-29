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
 * Fused per-stream grouped RMSNorm ({@code grouped_rms_norm}).
 * Inputs: {@code x [..., hc * D]}, {@code weight [hc * D]} (or any view with {@code hc * D} elements).
 * Normalizes each contiguous {@code D}-element stream slice in FP32 and scales by {@code weight[s*D + d]}.
 * Output: {@code [..., hc * D]} in target dtype.
 */
public class GroupedRmsNorm extends DynamicCustomOp {

    public GroupedRmsNorm() {
    }

    public GroupedRmsNorm(SameDiff sd, SDVariable x, SDVariable weight,
                          int hc, double eps, DataType outputDtype) {
        super(null, sd, new SDVariable[]{x, weight});
        addIArgument(hc, WideStreamReadRmsNorm.encodeOutDtype(outputDtype));
        addTArgument(eps);
    }

    public GroupedRmsNorm(INDArray x, INDArray weight,
                          int hc, double eps, DataType outputDtype) {
        super(null, new INDArray[]{x, weight}, null);
        addIArgument(hc, WideStreamReadRmsNorm.encodeOutDtype(outputDtype));
        addTArgument(eps);
    }

    @Override
    public String opName() {
        return "grouped_rms_norm";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 2,
                "GroupedRmsNorm requires 2 inputs");
        int code = iArguments.size() > 1 ? iArguments.get(1).intValue() : 0;
        DataType outType;
        if (code == 1) outType = DataType.FLOAT;
        else if (code == 2) outType = DataType.HALF;
        else if (code == 3) outType = DataType.BFLOAT16;
        else outType = inputDataTypes.get(0);
        return Collections.singletonList(outType);
    }
}
