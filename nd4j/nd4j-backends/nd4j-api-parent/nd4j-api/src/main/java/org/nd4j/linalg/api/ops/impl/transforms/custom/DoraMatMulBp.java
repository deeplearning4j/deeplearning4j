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
 * Backpropagation op for DoRA (Weight-Decomposed Low-Rank Adaptation) fused matrix multiplication.
 * <p>
 * Computes gradients for all trainable parameters of the DoRA forward pass.
 * <p>
 * Inputs:
 * <ul>
 *   <li>input: [batch, in_features]</li>
 *   <li>weight: [out_features, in_features] (base model weight; freezing is a training-time
 *       concern, not an op-level one - this op returns its true gradient)</li>
 *   <li>loraA: [r, in_features] (trainable)</li>
 *   <li>loraB: [out_features, r] (trainable)</li>
 *   <li>magnitude: [out_features] or [out_features, 1] (trainable)</li>
 *   <li>dLdOut: [batch, out_features] (upstream gradient)</li>
 * </ul>
 * <p>
 * Outputs (5 gradients):
 * <ul>
 *   <li>dLdInput: [batch, in_features]</li>
 *   <li>dLdWeight: [out_features, in_features]</li>
 *   <li>dLdLoraA: [r, in_features]</li>
 *   <li>dLdLoraB: [out_features, r]</li>
 *   <li>dLdMagnitude: [out_features]</li>
 * </ul>
 *
 * @author Adam Gibson
 * @see DoraMatMul
 */
@NoArgsConstructor
public class DoraMatMulBp extends DynamicCustomOp {

    private double scaling = 1.0;
    private double eps = 1e-8;

    public DoraMatMulBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                        @NonNull SDVariable weight, @NonNull SDVariable loraA,
                        @NonNull SDVariable loraB, @NonNull SDVariable magnitude,
                        @NonNull SDVariable dLdOut, double scaling, double eps) {
        super(null, sameDiff, new SDVariable[]{input, weight, loraA, loraB, magnitude, dLdOut}, false);
        this.scaling = scaling;
        this.eps = eps;
        addTArgument(scaling, 0.0, eps);
        addBArgument(true);
    }

    public DoraMatMulBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                        @NonNull SDVariable weight, @NonNull SDVariable loraA,
                        @NonNull SDVariable loraB, @NonNull SDVariable magnitude,
                        @NonNull SDVariable dLdOut, double scaling) {
        this(sameDiff, input, weight, loraA, loraB, magnitude, dLdOut, scaling, 1e-8);
    }

    public DoraMatMulBp(@NonNull INDArray input, @NonNull INDArray weight,
                        @NonNull INDArray loraA, @NonNull INDArray loraB,
                        @NonNull INDArray magnitude, @NonNull INDArray dLdOut,
                        double scaling, double eps) {
        super(null, new INDArray[]{input, weight, loraA, loraB, magnitude, dLdOut}, null);
        this.scaling = scaling;
        this.eps = eps;
        addTArgument(scaling, 0.0, eps);
        addBArgument(true);
    }

    @Override
    public String opName() {
        return "dora_matmul_bp";
    }

    /**
     * dora_matmul_bp (native generic/nn/dora_matmul.cpp): with loraDelta=scaling*(loraB@loraA),
     * wEff=weight+loraDelta, norm=sqrt(sum(wEff*wEff,axis=1,keepDims=true)+eps),
     * direction=wEff/norm, magExpanded=reshape(magnitude,[outFeatures,1]),
     * finalWeight=direction*magExpanded, dLdOutTimesInput=dLdOut^T@input: dLdInput =
     * dLdOut@finalWeight, dLdMagnitude = sum(dLdOutTimesInput*direction, axis=1), dLdLoraA =
     * scaling*(loraB^T@gradDirection), dLdLoraB = scaling*(gradDirection@loraA^T), where
     * gradDirection = magExpanded*(dLdOutTimesInput - direction*gradMagKeep)/norm is the exact
     * dL/d(wEff) through the row normalization (gradMagKeep = sum(dLdOutTimesInput*direction,
     * axis=1, keepDims=true)). wEff=weight+scaling*(loraB@loraA) makes dWeff/dWeight the
     * identity, so dLdWeight = gradDirection and its upstream gradient (uWeight) joins the same
     * gGradDirection accumulator as O4/O5. The second derivative flows back through norm's and
     * direction's dependency on wEff (hence weight/loraA/loraB).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable input = arg(0);
        SDVariable weight = arg(1);
        SDVariable loraA = arg(2);
        SDVariable loraB = arg(3);
        SDVariable magnitude = arg(4);
        SDVariable dLdOut = arg(5);
        SDVariable uInput = gradient.get(0);
        SDVariable uWeight = gradient.get(1);
        SDVariable uLoraA = gradient.get(2);
        SDVariable uLoraB = gradient.get(3);
        SDVariable uMagnitude = gradient.get(4);

        SDVariable loraDelta = loraB.mmul(null, loraA, MMulTranspose.allFalse()).mul(scaling);
        SDVariable wEff = weight.add(loraDelta);
        SDVariable wEffSquared = wEff.mul(wEff);
        SDVariable normSquared = wEffSquared.sum(true, 1).add(eps);
        SDVariable norm = sameDiff.math().sqrt(normSquared);
        SDVariable direction = wEff.div(norm);
        SDVariable magExpanded = sameDiff.reshape(magnitude, -1, 1);
        SDVariable finalWeight = direction.mul(magExpanded);
        SDVariable dLdOutTimesInput = dLdOut.mmul(null, input, new MMulTranspose(true, false, false));
        SDVariable gradMagKeep = dLdOutTimesInput.mul(direction).sum(true, 1);
        SDVariable tangent = dLdOutTimesInput.sub(direction.mul(gradMagKeep));
        SDVariable gradDirectionTemp = tangent.mul(magExpanded);
        SDVariable gradDirection = gradDirectionTemp.div(norm);

        // O1 = dLdOut @ finalWeight
        SDVariable gDLdOutFromO1 = uInput.mmul(null, finalWeight, new MMulTranspose(false, true, false));
        SDVariable gFinalWeight = dLdOut.mmul(null, uInput, new MMulTranspose(true, false, false));

        // O4 = scaling*(loraB^T@gradDirection)
        SDVariable gLoraBFromO4 = gradDirection.mmul(null, uLoraA, new MMulTranspose(false, true, false)).mul(scaling);
        SDVariable gGradDirectionFromO4 = loraB.mmul(null, uLoraA, MMulTranspose.allFalse()).mul(scaling);

        // O5 = scaling*(gradDirection@loraA^T)
        SDVariable gGradDirectionFromO5 = uLoraB.mmul(null, loraA, MMulTranspose.allFalse()).mul(scaling);
        SDVariable gLoraAFromO5 = uLoraB.mmul(null, gradDirection, new MMulTranspose(true, false, false)).mul(scaling);

        // dLdWeight = gradDirection exactly (dWeff/dWeight = I); fold its upstream gradient in.
        SDVariable gGradDirection = gGradDirectionFromO4.add(gGradDirectionFromO5).add(uWeight);

        // O3 = sum(gradMagTemp,axis=1,keepDims=false); gradMagTemp = dLdOutTimesInput*direction
        SDVariable gGradMagTemp = sameDiff.expandDims(uMagnitude, 1);
        SDVariable gDLdOutTimesInputFromD = gGradMagTemp.mul(direction);
        SDVariable gDirectionFromD = gGradMagTemp.mul(dLdOutTimesInput);

        // gradDirection = gradDirectionTemp/norm (broadcast divide)
        SDVariable gGradDirectionTemp = gGradDirection.div(norm);
        SDVariable gNormFromE = gGradDirection.mul(gradDirection).sum(true, 1).div(norm).mul(-1.0);

        // gradDirectionTemp = tangent*magExpanded (broadcast multiply)
        SDVariable gTangent = gGradDirectionTemp.mul(magExpanded);
        SDVariable gMagExpandedFromF = gGradDirectionTemp.mul(tangent).sum(true, 1);

        // tangent = dLdOutTimesInput - direction*gradMagKeep
        SDVariable gGradMagKeep = gTangent.mul(direction).sum(true, 1).mul(-1.0);
        SDVariable gDirectionFromT = gTangent.mul(gradMagKeep).mul(-1.0);

        // gradMagKeep = sum(dLdOutTimesInput*direction, axis=1, keepDims=true)
        SDVariable gDLdOutTimesInputFromK = gGradMagKeep.mul(direction);
        SDVariable gDirectionFromK = gGradMagKeep.mul(dLdOutTimesInput);

        SDVariable gDLdOutTimesInput = gDLdOutTimesInputFromD.add(gTangent).add(gDLdOutTimesInputFromK);

        // dLdOutTimesInput = dLdOut^T@input  =>  dA(dLdOut) = input@dC^T, dB(input) = dLdOut@dC
        SDVariable gDLdOutFromG = input.mmul(null, gDLdOutTimesInput, new MMulTranspose(false, true, false));
        SDVariable gInput = dLdOut.mmul(null, gDLdOutTimesInput, MMulTranspose.allFalse());

        // finalWeight = direction*magExpanded (broadcast multiply)
        SDVariable gDirectionFromH = gFinalWeight.mul(magExpanded);
        SDVariable gMagExpandedFromH = gFinalWeight.mul(direction).sum(true, 1);

        SDVariable gDirection = gDirectionFromD.add(gDirectionFromH).add(gDirectionFromT).add(gDirectionFromK);
        SDVariable gMagExpanded = gMagExpandedFromF.add(gMagExpandedFromH);

        // magExpanded = reshape(magnitude, [-1, 1]); magnitude is [out] or [out, 1]
        SDVariable gMagnitude = sameDiff.reshape(gMagExpanded, sameDiff.shape(magnitude));

        // direction = wEff/norm (broadcast divide)
        SDVariable gWEffFromJ = gDirection.div(norm);
        SDVariable gNormFromJ = gDirection.mul(direction).sum(true, 1).div(norm).mul(-1.0);

        SDVariable gNorm = gNormFromE.add(gNormFromJ);

        // norm = sqrt(normSquared)
        SDVariable gNormSquared = gNorm.div(norm.mul(2.0));

        // normSquared = sum(wEffSquared,axis=1,keepDims=true) + eps (already correct broadcast shape)
        SDVariable gWEffSquared = gNormSquared;

        // wEffSquared = wEff*wEff
        SDVariable gWEffFromM = gWEffSquared.mul(wEff).mul(2.0);

        SDVariable gWEff = gWEffFromJ.add(gWEffFromM);

        // wEff = weight + loraDelta
        SDVariable gWeight = gWEff;
        SDVariable gLoraDelta = gWEff;

        // loraDelta = scaling*(loraB@loraA)
        SDVariable gLoraBFromO = gLoraDelta.mmul(null, loraA, new MMulTranspose(false, true, false)).mul(scaling);
        SDVariable gLoraAFromO = loraB.mmul(null, gLoraDelta, new MMulTranspose(true, false, false)).mul(scaling);

        SDVariable gLoraA = gLoraAFromO5.add(gLoraAFromO);
        SDVariable gLoraB = gLoraBFromO4.add(gLoraBFromO);
        SDVariable gDLdOut = gDLdOutFromO1.add(gDLdOutFromG);

        return Arrays.asList(gInput, gWeight, gLoraA, gLoraB, gMagnitude, gDLdOut);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 6,
            "Expected 6 input data types, got %s", inputDataTypes);
        // Gradient i is operand i's: that type when the floating-only outputs admit it, otherwise the operands' joined
        // floating type (dora_matmul_bp's shape function, widened_gradient_operands.h).
        return JoinedFloatingOutputType.gradientsOf(inputDataTypes, 5);
    }

    @Override
    public int getNumOutputs() {
        return 5;
    }
}
