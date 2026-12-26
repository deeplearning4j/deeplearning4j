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
 * Sparse indexed / token-grouped routed MoE FFN ({@code moe_indexed_ffn}).
 *
 * <p>Computes {@code out[t] = sum_k topkWeights[t,k] * (act(x[t] @ W_up[e]^T) @ W_down[e]^T)}
 * directly against packed MXFP4 ({@code UINT8} E2M1 + {@code UINT8} UE8M0 scales) or dense
 * floating expert banks without dequantizing or gathering full expert tensors.
 */
public class MoeIndexedFfn extends DynamicCustomOp {

    public static final int ACT_CLAMPED_SQUARED_RELU = 0;
    public static final int ACT_SQUARED_RELU = 1;
    public static final int ACT_SILU = 2;

    public MoeIndexedFfn() {
    }

    public MoeIndexedFfn(SameDiff sd, SDVariable x, SDVariable wUp, SDVariable wDown,
                         SDVariable topkIdx, SDVariable topkWeights,
                         SDVariable wUpScale, SDVariable wDownScale,
                         int actKind, float clampScale, boolean floatOutput) {
        super(null, sd, (wUpScale != null && wDownScale != null)
                ? new SDVariable[]{x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale}
                : new SDVariable[]{x, wUp, wDown, topkIdx, topkWeights});
        addIArgument(actKind, floatOutput ? 1 : 0);
        addTArgument(clampScale);
    }

    public MoeIndexedFfn(INDArray x, INDArray wUp, INDArray wDown,
                         INDArray topkIdx, INDArray topkWeights,
                         INDArray wUpScale, INDArray wDownScale,
                         int actKind, float clampScale, boolean floatOutput) {
        super(null, (wUpScale != null && wDownScale != null)
                ? new INDArray[]{x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale}
                : new INDArray[]{x, wUp, wDown, topkIdx, topkWeights}, null);
        addIArgument(actKind, floatOutput ? 1 : 0);
        addTArgument(clampScale);
    }

    @Override
    public String opName() {
        return "moe_indexed_ffn";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && (inputDataTypes.size() == 5 || inputDataTypes.size() == 7),
                "MoeIndexedFfn requires 5 (dense) or 7 (packed MXFP4) inputs");
        DataType xType = inputDataTypes.get(0);
        Preconditions.checkArgument(xType.isFPType(),
                "MoeIndexedFfn input x must be floating point, got %s", xType);
        boolean floatOut = iArguments.size() > 1 && iArguments.get(1) == 1;
        return Collections.singletonList(floatOut ? DataType.FLOAT : xType);
    }
}
