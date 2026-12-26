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
 * Fused clamped squared-ReLU activation ({@code clamped_squared_relu}):
 * {@code relu(clamp * tanh(x / clamp))^2}, computed in FP32 with optional NVFP4 amax fusion.
 */
public class ClampedSquaredRelu extends DynamicCustomOp {

    public ClampedSquaredRelu() {
    }

    public ClampedSquaredRelu(SameDiff sd, SDVariable x, float clampScale) {
        super(null, sd, new SDVariable[]{x});
        addTArgument(clampScale);
    }

    public ClampedSquaredRelu(INDArray x, float clampScale) {
        super(null, new INDArray[]{x}, null);
        addTArgument(clampScale);
    }

    @Override
    public String opName() {
        return "clamped_squared_relu";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 1,
                "ClampedSquaredRelu requires 1 input");
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
