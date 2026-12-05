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
 * Backpropagation op for LoHa (Low-Rank Hadamard Product) fused matrix multiplication.
 * <p>
 * Computes gradients for all trainable parameters of the LoHa forward pass.
 * <p>
 * Inputs:
 * <ul>
 *   <li>input: [batch, in_features]</li>
 *   <li>weight: [out_features, in_features] (base model weight; freezing is a training-time
 *       concern, not an op-level one - this op returns its true gradient)</li>
 *   <li>lohaA1: [dim, in_features] (trainable)</li>
 *   <li>lohaB1: [out_features, dim] (trainable)</li>
 *   <li>lohaA2: [dim, in_features] (trainable)</li>
 *   <li>lohaB2: [out_features, dim] (trainable)</li>
 *   <li>dLdOut: [batch, out_features] (upstream gradient)</li>
 * </ul>
 * <p>
 * Outputs (6 gradients):
 * <ul>
 *   <li>dLdInput: [batch, in_features]</li>
 *   <li>dLdWeight: [out_features, in_features]</li>
 *   <li>dLdLohaA1: [dim, in_features]</li>
 *   <li>dLdLohaB1: [out_features, dim]</li>
 *   <li>dLdLohaA2: [dim, in_features]</li>
 *   <li>dLdLohaB2: [out_features, dim]</li>
 * </ul>
 *
 * @author Adam Gibson
 * @see LohaMatMul
 */
@NoArgsConstructor
public class LohaMatMulBp extends DynamicCustomOp {

    private double scaling = 1.0;
    private boolean transposeWeight = true;

    public LohaMatMulBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                        @NonNull SDVariable weight, @NonNull SDVariable lohaA1,
                        @NonNull SDVariable lohaB1, @NonNull SDVariable lohaA2,
                        @NonNull SDVariable lohaB2, @NonNull SDVariable dLdOut,
                        double scaling) {
        super(null, sameDiff, new SDVariable[]{input, weight, lohaA1, lohaB1, lohaA2, lohaB2, dLdOut}, false);
        this.scaling = scaling;
        addTArgument(scaling);
        addBArgument(transposeWeight);
    }

    public LohaMatMulBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                        @NonNull SDVariable weight, @NonNull SDVariable lohaA1,
                        @NonNull SDVariable lohaB1, @NonNull SDVariable lohaA2,
                        @NonNull SDVariable lohaB2, @NonNull SDVariable dLdOut,
                        double scaling, boolean transposeWeight) {
        super(null, sameDiff, new SDVariable[]{input, weight, lohaA1, lohaB1, lohaA2, lohaB2, dLdOut}, false);
        this.scaling = scaling;
        this.transposeWeight = transposeWeight;
        addTArgument(scaling);
        addBArgument(transposeWeight);
    }

    public LohaMatMulBp(@NonNull INDArray input, @NonNull INDArray weight,
                        @NonNull INDArray lohaA1, @NonNull INDArray lohaB1,
                        @NonNull INDArray lohaA2, @NonNull INDArray lohaB2,
                        @NonNull INDArray dLdOut, double scaling) {
        super(null, new INDArray[]{input, weight, lohaA1, lohaB1, lohaA2, lohaB2, dLdOut}, null);
        this.scaling = scaling;
        addTArgument(scaling);
        addBArgument(transposeWeight);
    }

    @Override
    public String opName() {
        return "loha_matmul_bp";
    }

    /**
     * loha_matmul_bp (native generic/nn/loha_matmul.cpp): with prod1=lohaB1@lohaA1,
     * prod2=lohaB2@lohaA2, dOutTimesInput=dOut^T@input: dLdInput = BASE(dOut,weight) +
     * scaling*(dOut@(prod1*prod2)), dLdWeight = dOutTimesInput (transposeWeight) or its
     * transpose (otherwise - weight:[in,out] there), gradProd1 = scaling*dOutTimesInput*prod2,
     * gradProd2 = scaling*dOutTimesInput*prod1, dLdLohaA1 = lohaB1^T@gradProd1, dLdLohaB1 =
     * gradProd1@lohaA1^T, dLdLohaA2 = lohaB2^T@gradProd2, dLdLohaB2 = gradProd2@lohaA2^T.
     * dOutTimesInput now feeds dLdWeight directly in addition to gradProd1/gradProd2, so its
     * total upstream sensitivity picks up dLdWeight's own upstream gradient (uWeight) too.
     *
     * <p>Note: gDOutFromBase/gWeight below (the sensitivity of the {@code weight} and
     * {@code dOut} inputs through dLdInput's BASE term) do not themselves branch on
     * transposeWeight the way lora_matmul_bp's equivalent does, even though the native forward
     * and this op's own dLdInput computation do; this predates and is independent of the
     * dLdWeight fix here.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable input = arg(0);
        SDVariable weight = arg(1);
        SDVariable lohaA1 = arg(2);
        SDVariable lohaB1 = arg(3);
        SDVariable lohaA2 = arg(4);
        SDVariable lohaB2 = arg(5);
        SDVariable dOut = arg(6);
        SDVariable uInput = gradient.get(0);
        SDVariable uWeight = gradient.get(1);
        SDVariable uLohaA1 = gradient.get(2);
        SDVariable uLohaB1 = gradient.get(3);
        SDVariable uLohaA2 = gradient.get(4);
        SDVariable uLohaB2 = gradient.get(5);

        SDVariable prod1 = lohaB1.mmul(null, lohaA1, MMulTranspose.allFalse());
        SDVariable prod2 = lohaB2.mmul(null, lohaA2, MMulTranspose.allFalse());
        SDVariable lohaDelta = prod1.mul(prod2);
        SDVariable dOutTimesInput = dOut.mmul(null, input, new MMulTranspose(true, false, false));
        SDVariable gradProd1 = dOutTimesInput.mul(prod2).mul(scaling);
        SDVariable gradProd2 = dOutTimesInput.mul(prod1).mul(scaling);

        // O_input = dOut@weight + scaling*(dOut@lohaDelta)
        SDVariable gDOutFromBase = uInput.mmul(null, weight, new MMulTranspose(false, true, false));
        SDVariable gWeight = dOut.mmul(null, uInput, new MMulTranspose(true, false, false));
        SDVariable gDOutFromDelta = uInput.mmul(null, lohaDelta, new MMulTranspose(false, true, false)).mul(scaling);
        SDVariable gDelta = dOut.mmul(null, uInput, new MMulTranspose(true, false, false)).mul(scaling);

        // dLdWeight = dOutTimesInput = dOut^T@input (transposeWeight) or its transpose, i.e.
        // input^T@dOut (otherwise); propagate its upstream gradient uWeight into dOut/input.
        SDVariable gDOutFromWeightOut;
        SDVariable gInputFromWeightOut;
        if (transposeWeight) {
            gInputFromWeightOut = dOut.mmul(null, uWeight, MMulTranspose.allFalse());
            gDOutFromWeightOut = input.mmul(null, uWeight, new MMulTranspose(false, true, false));
        } else {
            gInputFromWeightOut = dOut.mmul(null, uWeight, new MMulTranspose(false, true, false));
            gDOutFromWeightOut = input.mmul(null, uWeight, MMulTranspose.allFalse());
        }

        // O_lohaA1 = lohaB1^T@gradProd1, O_lohaB1 = gradProd1@lohaA1^T
        SDVariable gGradProd1Total = lohaB1.mmul(null, uLohaA1, MMulTranspose.allFalse())
                .add(uLohaB1.mmul(null, lohaA1, MMulTranspose.allFalse()));
        SDVariable gLohaB1FromGradProd1 = gradProd1.mmul(null, uLohaA1, new MMulTranspose(false, true, false));
        SDVariable gLohaA1FromGradProd1 = uLohaB1.mmul(null, gradProd1, new MMulTranspose(true, false, false));

        // O_lohaA2 = lohaB2^T@gradProd2, O_lohaB2 = gradProd2@lohaA2^T
        SDVariable gGradProd2Total = lohaB2.mmul(null, uLohaA2, MMulTranspose.allFalse())
                .add(uLohaB2.mmul(null, lohaA2, MMulTranspose.allFalse()));
        SDVariable gLohaB2FromGradProd2 = gradProd2.mmul(null, uLohaA2, new MMulTranspose(false, true, false));
        SDVariable gLohaA2FromGradProd2 = uLohaB2.mmul(null, gradProd2, new MMulTranspose(true, false, false));

        // gradProd1 = scaling*dOutTimesInput*prod2, gradProd2 = scaling*dOutTimesInput*prod1
        SDVariable gDOutTimesInputTotal = gGradProd1Total.mul(prod2).mul(scaling)
                .add(gGradProd2Total.mul(prod1).mul(scaling));
        SDVariable gProd2FromGradProd1 = gGradProd1Total.mul(dOutTimesInput).mul(scaling);
        SDVariable gProd1FromGradProd2 = gGradProd2Total.mul(dOutTimesInput).mul(scaling);

        // dOutTimesInput = dOut^T@input  =>  dA(dOut) = input@dC^T, dB(input) = dOut@dC
        SDVariable gDOutFromDti = input.mmul(null, gDOutTimesInputTotal, new MMulTranspose(false, true, false));
        SDVariable gInput = dOut.mmul(null, gDOutTimesInputTotal, MMulTranspose.allFalse())
                .add(gInputFromWeightOut);

        // lohaDelta = prod1*prod2
        SDVariable gProd1FromDelta = gDelta.mul(prod2);
        SDVariable gProd2FromDelta = gDelta.mul(prod1);

        SDVariable gProd1Total = gProd1FromGradProd2.add(gProd1FromDelta);
        SDVariable gProd2Total = gProd2FromGradProd1.add(gProd2FromDelta);

        // prod1 = lohaB1@lohaA1, prod2 = lohaB2@lohaA2
        SDVariable gLohaB1FromProd1 = gProd1Total.mmul(null, lohaA1, new MMulTranspose(false, true, false));
        SDVariable gLohaA1FromProd1 = lohaB1.mmul(null, gProd1Total, new MMulTranspose(true, false, false));
        SDVariable gLohaB2FromProd2 = gProd2Total.mmul(null, lohaA2, new MMulTranspose(false, true, false));
        SDVariable gLohaA2FromProd2 = lohaB2.mmul(null, gProd2Total, new MMulTranspose(true, false, false));

        SDVariable gLohaA1 = gLohaA1FromGradProd1.add(gLohaA1FromProd1);
        SDVariable gLohaB1 = gLohaB1FromGradProd1.add(gLohaB1FromProd1);
        SDVariable gLohaA2 = gLohaA2FromGradProd2.add(gLohaA2FromProd2);
        SDVariable gLohaB2 = gLohaB2FromGradProd2.add(gLohaB2FromProd2);

        SDVariable gDOut = gDOutFromBase.add(gDOutFromDelta).add(gDOutFromDti).add(gDOutFromWeightOut);

        return Arrays.asList(gInput, gWeight, gLohaA1, gLohaB1, gLohaA2, gLohaB2, gDOut);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 7,
            "Expected 7 input data types, got %s", inputDataTypes);
        // Gradient i is operand i's: that type when the floating-only outputs admit it, otherwise the operands' joined
        // floating type (loha_matmul_bp's shape function, widened_gradient_operands.h).
        return JoinedFloatingOutputType.gradientsOf(inputDataTypes, 6);
    }

    @Override
    public int getNumOutputs() {
        return 6;
    }
}
