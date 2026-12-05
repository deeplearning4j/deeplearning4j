/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Backward pass for fused GatedMLP (GEMM + SwiGLU).
 *
 * Input: 0: x [M,K], 1: W_gate [K,N], 2: W_up [K,N], 3: gradOut [M,N]
 * Output: 0: d_x [M,K], 1: d_W_gate [K,N], 2: d_W_up [K,N]
 */
@NoArgsConstructor
public class FusedGemmSwigluBp extends DynamicCustomOp {

    public FusedGemmSwigluBp(SameDiff sd, SDVariable x, SDVariable wGate, SDVariable wUp,
                             SDVariable gradOut) {
        super(null, sd, new SDVariable[]{x, wGate, wUp, gradOut}, false);
    }

    @Override
    public String opName() {
        return "fused_gemm_swiglu_bp";
    }

    /**
     * fused_gemm_swiglu_bp (native generic/nn/llm_ops.cpp): with gate=x@wGate, up=x@wUp, this op's
     * (dGateVal,dUpVal) pair is exactly swish_mul_bp(gate,up,gradOut)'s own two outputs (silu(gate)
     * is identical to swish(gate), and gradOut/gate/up all share one shape here so swish_mul_bp's
     * internal reduceToShape is a no-op) - so a SwishMulBp instance is reused directly for that
     * part of the second derivative. dX = dGateVal@wGate^T + dUpVal@wUp^T, dWGate = x^T@dGateVal,
     * dWUp = x^T@dUpVal close the remaining two matmul layers by hand.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable x = arg(0);
        SDVariable wGate = arg(1);
        SDVariable wUp = arg(2);
        SDVariable gradOut = arg(3);
        SDVariable uX = gradient.get(0);
        SDVariable uWGate = gradient.get(1);
        SDVariable uWUp = gradient.get(2);

        SDVariable gate = x.mmul(null, wGate, MMulTranspose.allFalse());
        SDVariable up = x.mmul(null, wUp, MMulTranspose.allFalse());

        SwishMulBp swishBp = new SwishMulBp(sameDiff, gate, up, gradOut);
        SDVariable[] swishOut = swishBp.outputVariables();
        SDVariable dGateVal = swishOut[0];
        SDVariable dUpVal = swishOut[1];

        // dX = dGateVal@wGate^T + dUpVal@wUp^T
        SDVariable gDGateVal = uX.mmul(null, wGate, MMulTranspose.allFalse())
                .add(x.mmul(null, uWGate, MMulTranspose.allFalse()));
        SDVariable gDUpVal = uX.mmul(null, wUp, MMulTranspose.allFalse())
                .add(x.mmul(null, uWUp, MMulTranspose.allFalse()));

        List<SDVariable> swishGrads = swishBp.doDiff(Arrays.asList(gDGateVal, gDUpVal));
        SDVariable gGate = swishGrads.get(0);
        SDVariable gUp = swishGrads.get(1);
        SDVariable gGradOut = swishGrads.get(2);

        // dWGate = x^T@dGateVal
        SDVariable gWGateFromDWGate = uX.mmul(null, dGateVal, new MMulTranspose(true, false, false));
        SDVariable gWGateFromGate = x.mmul(null, gGate, new MMulTranspose(true, false, false));
        SDVariable gWGate = gWGateFromDWGate.add(gWGateFromGate);

        // dWUp = x^T@dUpVal
        SDVariable gWUpFromDWUp = uX.mmul(null, dUpVal, new MMulTranspose(true, false, false));
        SDVariable gWUpFromUp = x.mmul(null, gUp, new MMulTranspose(true, false, false));
        SDVariable gWUp = gWUpFromDWUp.add(gWUpFromUp);

        // gate = x@wGate, up = x@wUp
        SDVariable gXFromDWGate = dGateVal.mmul(null, uWGate, new MMulTranspose(false, true, false));
        SDVariable gXFromDWUp = dUpVal.mmul(null, uWUp, new MMulTranspose(false, true, false));
        SDVariable gXFromGate = gGate.mmul(null, wGate, new MMulTranspose(false, true, false));
        SDVariable gXFromUp = gUp.mmul(null, wUp, new MMulTranspose(false, true, false));
        SDVariable gX = gXFromDWGate.add(gXFromDWUp).add(gXFromGate).add(gXFromUp);

        return Arrays.asList(gX, gWGate, gWUp, gGradOut);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1), inputDataTypes.get(2));
    }

    @Override
    public int getNumOutputs() {
        return 3;
    }
}
