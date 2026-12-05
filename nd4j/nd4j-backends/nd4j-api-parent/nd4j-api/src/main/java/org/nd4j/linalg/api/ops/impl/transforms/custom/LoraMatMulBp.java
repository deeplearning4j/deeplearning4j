/*
 *  ******************************************************************************
 *  *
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
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Backpropagation op for LoRA (Low-Rank Adaptation) fused matrix multiplication.
 * <p>
 * Computes gradients for all trainable parameters of the LoRA forward pass.
 * <p>
 * Inputs:
 * <ul>
 *   <li>input: [batch, in_features]</li>
 *   <li>weight: [out_features, in_features] (base model weight; freezing is a training-time
 *       concern, not an op-level one - this op returns its true gradient)</li>
 *   <li>loraA: [r, in_features] (trainable)</li>
 *   <li>loraB: [out_features, r] (trainable)</li>
 *   <li>dLdOut: [batch, out_features] (upstream gradient)</li>
 * </ul>
 * <p>
 * Outputs (4 gradients):
 * <ul>
 *   <li>dLdInput: [batch, in_features]</li>
 *   <li>dLdWeight: [out_features, in_features]</li>
 *   <li>dLdLoraA: [r, in_features]</li>
 *   <li>dLdLoraB: [out_features, r]</li>
 * </ul>
 *
 * @author Adam Gibson
 * @see LoraMatMul
 */
@NoArgsConstructor
public class LoraMatMulBp extends DynamicCustomOp {

    private double scaling = 1.0;
    private boolean transposeWeight = true;

    public LoraMatMulBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                        @NonNull SDVariable weight, @NonNull SDVariable loraA,
                        @NonNull SDVariable loraB, @NonNull SDVariable dLdOut,
                        double scaling) {
        super(null, sameDiff, new SDVariable[]{input, weight, loraA, loraB, dLdOut}, false);
        this.scaling = scaling;
        addTArgument(scaling);
        addBArgument(transposeWeight);
    }

    public LoraMatMulBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                        @NonNull SDVariable weight, @NonNull SDVariable loraA,
                        @NonNull SDVariable loraB, @NonNull SDVariable dLdOut,
                        double scaling, boolean transposeWeight) {
        super(null, sameDiff, new SDVariable[]{input, weight, loraA, loraB, dLdOut}, false);
        this.scaling = scaling;
        this.transposeWeight = transposeWeight;
        addTArgument(scaling);
        addBArgument(transposeWeight);
    }

    public LoraMatMulBp(@NonNull INDArray input, @NonNull INDArray weight,
                        @NonNull INDArray loraA, @NonNull INDArray loraB,
                        @NonNull INDArray dLdOut, double scaling) {
        super(null, new INDArray[]{input, weight, loraA, loraB, dLdOut}, null);
        this.scaling = scaling;
        addTArgument(scaling);
        addBArgument(transposeWeight);
    }

    @Override
    public String opName() {
        return "lora_matmul_bp";
    }

    /**
     * lora_matmul_bp's own formula (native generic/nn/lora_matmul.cpp): with t = dOut@loraB and
     * t1 = input@loraA^T, dLdInput = BASE(dOut,weight) + scaling*(t@loraA), dLdWeight =
     * dOut^T@input (transposeWeight) or input^T@dOut (otherwise), dLdLoraA = scaling*t^T@input,
     * dLdLoraB = scaling*dOut^T@t1. t feeds dLdInput's lora term and dLdLoraA; t1 feeds only
     * dLdLoraB; dLdWeight feeds only dOut and input directly - differentiating this a second time
     * means backing up through those matmuls once their total upstream sensitivity is collected
     * from every place they are used, including dLdWeight's own upstream gradient (uWeight).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable input = arg(0);
        SDVariable weight = arg(1);
        SDVariable loraA = arg(2);
        SDVariable loraB = arg(3);
        SDVariable dOut = arg(4);
        SDVariable uInput = gradient.get(0);
        SDVariable uWeight = gradient.get(1);
        SDVariable uLoraA = gradient.get(2);
        SDVariable uLoraB = gradient.get(3);

        SDVariable t = dOut.mmul(null, loraB, MMulTranspose.allFalse());
        SDVariable t1 = input.mmul(null, loraA, new MMulTranspose(false, true, false));

        SDVariable gDOutFromBase;
        SDVariable gWeight;
        SDVariable gInputFromWeightOut;
        SDVariable gDOutFromWeightOut;
        if (transposeWeight) {
            // BASE: O_input_base = dOut @ weight (weight:[out,in], no transpose)
            gDOutFromBase = uInput.mmul(null, weight, new MMulTranspose(false, true, false));
            gWeight = dOut.mmul(null, uInput, new MMulTranspose(true, false, false));
            // dLdWeight = dOut^T@input; propagate its upstream gradient uWeight into dOut/input.
            gInputFromWeightOut = dOut.mmul(null, uWeight, MMulTranspose.allFalse());
            gDOutFromWeightOut = input.mmul(null, uWeight, new MMulTranspose(false, true, false));
        } else {
            // BASE: O_input_base = dOut @ weight^T (weight:[in,out])
            gDOutFromBase = uInput.mmul(null, weight, MMulTranspose.allFalse());
            gWeight = uInput.mmul(null, dOut, new MMulTranspose(true, false, false));
            // dLdWeight = input^T@dOut; propagate its upstream gradient uWeight into dOut/input.
            gInputFromWeightOut = dOut.mmul(null, uWeight, new MMulTranspose(false, true, false));
            gDOutFromWeightOut = input.mmul(null, uWeight, MMulTranspose.allFalse());
        }

        // g_t (total) = scaling*uInput@loraA^T [from dLdInput's lora term] + scaling*input@uLoraA^T [from dLdLoraA]
        SDVariable gT = uInput.mmul(null, loraA, new MMulTranspose(false, true, false)).mul(scaling)
                .add(input.mmul(null, uLoraA, new MMulTranspose(false, true, false)).mul(scaling));
        // g_t1 (total) = scaling*dOut@uLoraB [from dLdLoraB alone]
        SDVariable gT1 = dOut.mmul(null, uLoraB, MMulTranspose.allFalse()).mul(scaling);

        // Backward through t = dOut@loraB (bilinear, no transpose)
        SDVariable gDOutFromT = gT.mmul(null, loraB, new MMulTranspose(false, true, false));
        SDVariable gLoraB = dOut.mmul(null, gT, new MMulTranspose(true, false, false));

        // Backward through t1 = input@loraA^T (bilinear, transposeB=true)
        SDVariable gInputFromT1 = gT1.mmul(null, loraA, MMulTranspose.allFalse());
        SDVariable gLoraAFromT1 = gT1.mmul(null, input, new MMulTranspose(true, false, false));

        SDVariable gInputFromLoraTerm = t.mmul(null, uLoraA, MMulTranspose.allFalse()).mul(scaling);
        SDVariable gLoraAFromInputTerm = t.mmul(null, uInput, new MMulTranspose(true, false, false)).mul(scaling);
        SDVariable gDOutFromT1Term = t1.mmul(null, uLoraB, new MMulTranspose(false, true, false)).mul(scaling);

        SDVariable gInput = gInputFromLoraTerm.add(gInputFromT1).add(gInputFromWeightOut);
        SDVariable gLoraA = gLoraAFromInputTerm.add(gLoraAFromT1);
        SDVariable gDOut = gDOutFromBase.add(gDOutFromT).add(gDOutFromT1Term).add(gDOutFromWeightOut);

        return Arrays.asList(gInput, gWeight, gLoraA, gLoraB, gDOut);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 5,
            "Expected 5 input data types, got %s", inputDataTypes);
        // Gradient i is operand i's: that type when the floating-only outputs admit it, otherwise the operands' joined
        // floating type (lora_matmul_bp's shape function, widened_gradient_operands.h).
        return JoinedFloatingOutputType.gradientsOf(inputDataTypes, 4);
    }

    @Override
    public int getNumOutputs() {
        return 4;
    }
}
