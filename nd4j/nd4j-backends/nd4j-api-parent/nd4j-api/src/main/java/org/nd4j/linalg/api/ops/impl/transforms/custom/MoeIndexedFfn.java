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
    public static final int ACT_SWIGLU = 3;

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

    /** 1-projection (or fused gate_up when actKind==ACT_SWIGLU) with optional GGML-packed UINT8 expert stacks (-1 = dense). */
    public static MoeIndexedFfn ggmlPacked(SameDiff sd, SDVariable x, SDVariable wUp, SDVariable wDown,
                                           SDVariable topkIdx, SDVariable topkWeights,
                                           int actKind, float clampScale, boolean floatOutput,
                                           int upQuantType, int downQuantType) {
        MoeIndexedFfn op = new MoeIndexedFfn(sd, x, wUp, wDown, topkIdx, topkWeights, null, null,
                actKind, clampScale, floatOutput);
        if (upQuantType >= 0 || downQuantType >= 0) {
            op.addIArgument(upQuantType, downQuantType);
        }
        return op;
    }

    /** 6-input SwiGLU (separate wGate + wUp + wDown), supporting both dense floating and GGML-packed UINT8 stacks (-1 = dense). */
    public MoeIndexedFfn(SameDiff sd, SDVariable x, SDVariable wGate, SDVariable wUp, SDVariable wDown,
                         SDVariable topkIdx, SDVariable topkWeights,
                         boolean floatOutput, int gateQuantType, int upQuantType, int downQuantType) {
        super(null, sd, new SDVariable[]{x, wGate, wUp, wDown, topkIdx, topkWeights});
        if (gateQuantType >= 0 || upQuantType >= 0 || downQuantType >= 0) {
            addIArgument(ACT_SWIGLU, floatOutput ? 1 : 0, gateQuantType, upQuantType, downQuantType);
        } else {
            addIArgument(ACT_SWIGLU, floatOutput ? 1 : 0);
        }
        addTArgument(0.0f);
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

    public MoeIndexedFfn(INDArray x, INDArray wGate, INDArray wUp, INDArray wDown,
                         INDArray topkIdx, INDArray topkWeights,
                         boolean floatOutput, int gateQuantType, int upQuantType, int downQuantType) {
        super(null, new INDArray[]{x, wGate, wUp, wDown, topkIdx, topkWeights}, null);
        if (gateQuantType >= 0 || upQuantType >= 0 || downQuantType >= 0) {
            addIArgument(ACT_SWIGLU, floatOutput ? 1 : 0, gateQuantType, upQuantType, downQuantType);
        } else {
            addIArgument(ACT_SWIGLU, floatOutput ? 1 : 0);
        }
        addTArgument(0.0f);
    }

    public static MoeIndexedFfn ggmlPacked(INDArray x, INDArray wUp, INDArray wDown,
                                           INDArray topkIdx, INDArray topkWeights,
                                           int actKind, float clampScale, boolean floatOutput,
                                           int upQuantType, int downQuantType) {
        MoeIndexedFfn op = new MoeIndexedFfn(x, wUp, wDown, topkIdx, topkWeights, null, null,
                actKind, clampScale, floatOutput);
        if (upQuantType >= 0 || downQuantType >= 0) {
            op.addIArgument(upQuantType, downQuantType);
        }
        return op;
    }

    /** 9-input ModelOpt split-scale NVFP4 expert stack (UINT8 E2M1 + FLOAT8/UINT8 E4M3 group-16 scales + FLOAT32 global scales). */
    public static MoeIndexedFfn nvfp4(SameDiff sd, SDVariable x, SDVariable wUp, SDVariable wDown,
                                      SDVariable topkIdx, SDVariable topkWeights,
                                      SDVariable wUpScale, SDVariable wDownScale,
                                      SDVariable wUpGlobal, SDVariable wDownGlobal,
                                      int actKind, float clampScale, boolean floatOutput) {
        return new MoeIndexedFfn(sd, x, wUp, wDown, topkIdx, topkWeights,
                wUpScale, wDownScale, wUpGlobal, wDownGlobal, actKind, clampScale, floatOutput);
    }

    public MoeIndexedFfn(SameDiff sd, SDVariable x, SDVariable wUp, SDVariable wDown,
                         SDVariable topkIdx, SDVariable topkWeights,
                         SDVariable wUpScale, SDVariable wDownScale,
                         SDVariable wUpGlobal, SDVariable wDownGlobal,
                         int actKind, float clampScale, boolean floatOutput) {
        super(null, sd, new SDVariable[]{x, wUp, wDown, topkIdx, topkWeights,
                wUpScale, wDownScale, wUpGlobal, wDownGlobal});
        addIArgument(actKind, floatOutput ? 1 : 0);
        addTArgument(clampScale);
    }

    public static MoeIndexedFfn nvfp4(INDArray x, INDArray wUp, INDArray wDown,
                                      INDArray topkIdx, INDArray topkWeights,
                                      INDArray wUpScale, INDArray wDownScale,
                                      INDArray wUpGlobal, INDArray wDownGlobal,
                                      int actKind, float clampScale, boolean floatOutput) {
        return new MoeIndexedFfn(x, wUp, wDown, topkIdx, topkWeights,
                wUpScale, wDownScale, wUpGlobal, wDownGlobal, actKind, clampScale, floatOutput);
    }

    public MoeIndexedFfn(INDArray x, INDArray wUp, INDArray wDown,
                         INDArray topkIdx, INDArray topkWeights,
                         INDArray wUpScale, INDArray wDownScale,
                         INDArray wUpGlobal, INDArray wDownGlobal,
                         int actKind, float clampScale, boolean floatOutput) {
        super(null, new INDArray[]{x, wUp, wDown, topkIdx, topkWeights,
                wUpScale, wDownScale, wUpGlobal, wDownGlobal}, null);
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
        Preconditions.checkArgument(inputDataTypes != null
                        && (inputDataTypes.size() == 5 || inputDataTypes.size() == 6
                                || inputDataTypes.size() == 7 || inputDataTypes.size() == 9),
                "MoeIndexedFfn requires 5 (1-proj/fused), 6 (SwiGLU), 7 (split MXFP4), or 9 (split NVFP4) inputs");
        DataType xType = inputDataTypes.get(0);
        Preconditions.checkArgument(xType.isFPType(),
                "MoeIndexedFfn input x must be floating point, got %s", xType);
        boolean floatOut = iArguments.size() > 1 && iArguments.get(1) == 1;
        return Collections.singletonList(floatOut ? DataType.FLOAT : xType);
    }
}
