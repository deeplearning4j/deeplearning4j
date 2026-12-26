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
 * Fused N-stream wide-residual channel mix + update write ({@code wide_stream_mix_write}).
 * Computes {@code out[..., s_out, h] = sum_{s_in} mixW[s_out, s_in] * streams[..., s_in, h] + writeW[s_out] * update[..., h]}
 * in a single coalesced pass without 4D transposes or dense {@code 3x3} matmuls.
 */
public class WideStreamMixWrite extends DynamicCustomOp {

    public WideStreamMixWrite() {
    }

    public WideStreamMixWrite(SameDiff sd, SDVariable streams, SDVariable mixW,
                              SDVariable writeW, SDVariable update) {
        super(null, sd, new SDVariable[]{streams, mixW, writeW, update});
    }

    public WideStreamMixWrite(INDArray streams, INDArray mixW, INDArray writeW, INDArray update) {
        super(null, new INDArray[]{streams, mixW, writeW, update}, null);
    }

    @Override
    public String opName() {
        return "wide_stream_mix_write";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 4,
                "WideStreamMixWrite requires 4 inputs");
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
