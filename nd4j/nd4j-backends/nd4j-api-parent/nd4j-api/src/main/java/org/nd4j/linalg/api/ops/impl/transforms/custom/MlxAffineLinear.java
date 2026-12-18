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
 * MLX affine-quantized linear projection: {@code X[..., K] @ dequant(W, scales, biases)^T -> Y[..., N]}.
 *
 * <p>Matches {@code mlx::core::quantized_matmul(..., transpose=true, mode="affine")}:
 * {@code W} is {@code UINT32[N, K * bits / 32]} packed little-endian LSB-first, {@code scales} and
 * {@code biases} are {@code [N, K / groupSize]} floating-point tensors, {@code groupSize} is in
 * {@code {32, 64, 128}}, and {@code bits} is in {@code {2, 3, 4, 5, 6, 8}}.
 * Element {@code (n, k)} dequantizes as {@code q * scales[n, k / groupSize] + biases[n, k / groupSize]}.</p>
 *
 * <p>IArgs: {@code [groupSize, bits, floatOutput (0 or 1)]}.</p>
 */
public class MlxAffineLinear extends DynamicCustomOp {

    public MlxAffineLinear() {
        // Serialization restores inputs and IArgs.
    }

    public MlxAffineLinear(SameDiff sd, SDVariable x, SDVariable w, SDVariable scales, SDVariable biases,
                           int groupSize, int bits, boolean floatOutput) {
        super(null, sd, new SDVariable[]{x, w, scales, biases});
        addIArgument(groupSize, bits, floatOutput ? 1 : 0);
    }

    public MlxAffineLinear(INDArray x, INDArray w, INDArray scales, INDArray biases,
                           int groupSize, int bits, boolean floatOutput) {
        super(null, new INDArray[]{x, w, scales, biases}, null);
        addIArgument(groupSize, bits, floatOutput ? 1 : 0);
    }

    @Override
    public String opName() {
        return "mlx_affine_linear";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 4,
                "MlxAffineLinear requires four input dtypes (x, w, scales, biases)");
        DataType x = inputDataTypes.get(0);
        Preconditions.checkArgument(x.isFPType(),
                "MlxAffineLinear activation must be floating-point, got %s", x);
        Preconditions.checkArgument(inputDataTypes.get(1) == DataType.UINT32,
                "MlxAffineLinear weights must be UINT32, got %s", inputDataTypes.get(1));
        Preconditions.checkArgument(inputDataTypes.get(2).isFPType() && inputDataTypes.get(3).isFPType(),
                "MlxAffineLinear scales and biases must be floating-point, got %s and %s",
                inputDataTypes.get(2), inputDataTypes.get(3));
        Preconditions.checkArgument(iArguments.size() == 3
                        && (iArguments.get(2) == 0 || iArguments.get(2) == 1),
                "MlxAffineLinear requires three IArgs [groupSize, bits, floatOutput(0|1)]");
        return Collections.singletonList(iArguments.get(2) == 1 ? DataType.FLOAT : x);
    }
}
