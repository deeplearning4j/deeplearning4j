/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.linalg.api.ops.impl.transforms.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Fused sigmoid top-K MoE router ({@code moe_topk_sigmoid}).
 *
 * <p>Supports legacy biased sigmoid ({@code biasMode = 0}), score-space load-balancing bias with
 * unbiased routing weights ({@code biasMode = 1}, DeepSeek V3 / NemoChonk-Nano), and logit-space
 * load-balancing bias with unbiased routing weights ({@code biasMode = 2}, NemoChonk-Flash).
 * Outputs {@code [expertScores (same dtype as logits), expertIndices (INT32)]}.
 */
public class MoeTopkSigmoid extends DynamicCustomOp {

    public static final int BIAS_MODE_LEGACY = 0;
    public static final int BIAS_MODE_SCORE_SPACE = 1;
    public static final int BIAS_MODE_LOGIT_SPACE = 2;

    public MoeTopkSigmoid() {
    }

    public MoeTopkSigmoid(SameDiff sd, SDVariable gatingLogits, SDVariable expertBias,
                          int topK, boolean renormalize, int biasMode,
                          float routingScale, float normEps) {
        super(null, sd, expertBias != null
                ? new SDVariable[]{gatingLogits, expertBias}
                : new SDVariable[]{gatingLogits});
        addIArgument(topK, renormalize ? 1 : 0, biasMode);
        addTArgument(routingScale, normEps);
    }

    public MoeTopkSigmoid(INDArray gatingLogits, INDArray expertBias,
                          int topK, boolean renormalize, int biasMode,
                          float routingScale, float normEps) {
        super(null, expertBias != null
                ? new INDArray[]{gatingLogits, expertBias}
                : new INDArray[]{gatingLogits}, null);
        addIArgument(topK, renormalize ? 1 : 0, biasMode);
        addTArgument(routingScale, normEps);
    }

    @Override
    public String opName() {
        return "moe_topk_sigmoid";
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && (inputDataTypes.size() == 1 || inputDataTypes.size() == 2),
                "MoeTopkSigmoid requires 1 or 2 inputs");
        DataType logitsType = inputDataTypes.get(0);
        Preconditions.checkArgument(logitsType.isFPType(),
                "MoeTopkSigmoid gatingLogits must be floating point, got %s", logitsType);
        return Arrays.asList(logitsType, DataType.INT32);
    }
}
