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
 * Fused Qwen4 Gated Hyper-Connections residual stream combine ({@code hc_combine}).
 * Computes {@code out[..., s*D + d] = residual[..., s*D + d] + w_s * blockOut[..., d]} in FP32,
 * where {@code w_s = 2 * sigmoid(inject[..., s])} when optional {@code inject [..., hc]} is provided, else {@code 1}.
 */
public class HcCombine extends DynamicCustomOp {

    public HcCombine() {
    }

    public HcCombine(SameDiff sd, SDVariable residual, SDVariable blockOut, SDVariable inject,
                     int hc, DataType outputDtype) {
        super(null, sd, inject != null
                ? new SDVariable[]{residual, blockOut, inject}
                : new SDVariable[]{residual, blockOut});
        addIArgument(hc, WideStreamReadRmsNorm.encodeOutDtype(outputDtype));
    }

    public HcCombine(INDArray residual, INDArray blockOut, INDArray inject,
                     int hc, DataType outputDtype) {
        super(null, inject != null
                ? new INDArray[]{residual, blockOut, inject}
                : new INDArray[]{residual, blockOut}, null);
        addIArgument(hc, WideStreamReadRmsNorm.encodeOutDtype(outputDtype));
    }

    @Override
    public String opName() {
        return "hc_combine";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null
                        && (inputDataTypes.size() == 2 || inputDataTypes.size() == 3),
                "HcCombine requires 2 or 3 inputs");
        int code = iArguments.size() > 1 ? iArguments.get(1).intValue() : 0;
        DataType outType;
        if (code == 1) outType = DataType.FLOAT;
        else if (code == 2) outType = DataType.HALF;
        else if (code == 3) outType = DataType.BFLOAT16;
        else outType = inputDataTypes.get(0);
        return Collections.singletonList(outType);
    }
}
