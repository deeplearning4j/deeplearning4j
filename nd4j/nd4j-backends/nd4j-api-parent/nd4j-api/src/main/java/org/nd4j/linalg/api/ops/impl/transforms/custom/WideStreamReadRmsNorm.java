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
 * Fused N-stream wide-residual weighted read + RMSNorm ({@code wide_stream_read_rms_norm}).
 * Inputs: {@code streams [..., S, H]}, {@code readW [S]}, {@code normW [H]}.
 * Output: {@code [..., H]} in target dtype (with optional NVFP4 amax fusion on BF16/FP16).
 */
public class WideStreamReadRmsNorm extends DynamicCustomOp {

    public WideStreamReadRmsNorm() {
    }

    public static int encodeOutDtype(DataType dt) {
        if (dt == DataType.FLOAT) return 1;
        if (dt == DataType.HALF) return 2;
        if (dt == DataType.BFLOAT16) return 3;
        return 0;
    }

    public WideStreamReadRmsNorm(SameDiff sd, SDVariable streams, SDVariable readW, SDVariable normW,
                                 double eps, DataType outputDtype) {
        super(null, sd, new SDVariable[]{streams, readW, normW});
        addIArgument(encodeOutDtype(outputDtype));
        addTArgument(eps);
    }

    public WideStreamReadRmsNorm(INDArray streams, INDArray readW, INDArray normW,
                                 double eps, DataType outputDtype) {
        super(null, new INDArray[]{streams, readW, normW}, null);
        addIArgument(encodeOutDtype(outputDtype));
        addTArgument(eps);
    }

    @Override
    public String opName() {
        return "wide_stream_read_rms_norm";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 3,
                "WideStreamReadRmsNorm requires 3 inputs");
        int code = iArguments.isEmpty() ? 0 : iArguments.get(0).intValue();
        DataType outType;
        if (code == 1) outType = DataType.FLOAT;
        else if (code == 2) outType = DataType.HALF;
        else if (code == 3) outType = DataType.BFLOAT16;
        else outType = inputDataTypes.get(0);
        return Collections.singletonList(outType);
    }
}
