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
 * DFlash2 grouped dynamic depthwise K-tap causal convolution across a block ({@code dflash_grouped_conv}).
 *
 * <p>Computes {@code out[b, s, d] = sum_{t=0..taps-1, t <= (s % blockSize)} (base[t, d] + delta[b, s, t, d / groupSize]) * x[b, s - t, d]}
 * in FP32 accumulation and writes {@code [B, S, D]} in {@code x}'s data type.</p>
 */
public class DFlashGroupedConv extends DynamicCustomOp {

    public DFlashGroupedConv() {
    }

    public DFlashGroupedConv(SameDiff sd, SDVariable x, SDVariable delta, SDVariable base,
                             int blockSize, int groupSize, int taps) {
        super(null, sd, new SDVariable[]{x, delta, base});
        addIArgument(blockSize, groupSize, taps);
    }

    public DFlashGroupedConv(INDArray x, INDArray delta, INDArray base,
                             int blockSize, int groupSize, int taps) {
        super(null, new INDArray[]{x, delta, base}, null);
        addIArgument(blockSize, groupSize, taps);
    }

    @Override
    public String opName() {
        return "dflash_grouped_conv";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 3,
                "DFlashGroupedConv requires 3 inputs (x, delta, base)");
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
