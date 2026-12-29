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
 * Fused Qwen4 Gated Hyper-Connections sigmoid-gated stream mean ({@code hc_gated_mean}).
 * Computes {@code out[..., d] = (1 / hc) * sum_{s=0..hc-1} xn[..., s*D + d] * sigmoid(gate[..., s*D + d])}
 * in FP32 accumulation and writes {@code [..., D]} in target dtype.
 */
public class HcGatedMean extends DynamicCustomOp {

    public HcGatedMean() {
    }

    public HcGatedMean(SameDiff sd, SDVariable xn, SDVariable gate,
                       int hc, DataType outputDtype) {
        super(null, sd, new SDVariable[]{xn, gate});
        addIArgument(hc, WideStreamReadRmsNorm.encodeOutDtype(outputDtype));
    }

    public HcGatedMean(INDArray xn, INDArray gate,
                       int hc, DataType outputDtype) {
        super(null, new INDArray[]{xn, gate}, null);
        addIArgument(hc, WideStreamReadRmsNorm.encodeOutDtype(outputDtype));
    }

    @Override
    public String opName() {
        return "hc_gated_mean";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 2,
                "HcGatedMean requires 2 inputs");
        int code = iArguments.size() > 1 ? iArguments.get(1).intValue() : 0;
        DataType outType;
        if (code == 1) outType = DataType.FLOAT;
        else if (code == 2) outType = DataType.HALF;
        else if (code == 3) outType = DataType.BFLOAT16;
        else outType = inputDataTypes.get(0);
        return Collections.singletonList(outType);
    }
}
