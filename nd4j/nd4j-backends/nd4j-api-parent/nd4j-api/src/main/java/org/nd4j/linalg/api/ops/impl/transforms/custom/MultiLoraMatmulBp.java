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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.List;

/**
 * Backprop op for {@link MultiLoraMatmul}.
 *
 * <p>Computes gradients for the trainable inputs of multi_lora_matmul:
 * <ul>
 *   <li>dInput  [B, I]     — gradient w.r.t. input activations</li>
 *   <li>dLoraA  [A, I, R]  — gradient w.r.t. per-adapter down-projections</li>
 *   <li>dLoraB  [A, R, O]  — gradient w.r.t. per-adapter up-projections</li>
 * </ul>
 * baseWeight and adapterIds are frozen/discrete; their gradients are not produced here.
 *
 * <b>Inputs (positional):</b>
 * <ol>
 *   <li>input       [B, I]</li>
 *   <li>baseWeight  [I, O]  (frozen — used for computing dInput but not updated)</li>
 *   <li>loraA       [A, I, R]</li>
 *   <li>loraB       [A, R, O]</li>
 *   <li>adapterIds  [B] INT64</li>
 *   <li>gradOut     [B, O]  upstream gradient</li>
 * </ol>
 *
 * <b>Float args:</b>
 * <ol>
 *   <li>alpha — LoRA scaling</li>
 * </ol>
 *
 * <b>Outputs:</b> [dInput, dLoraA, dLoraB]
 */
@NoArgsConstructor
public class MultiLoraMatmulBp extends DynamicCustomOp {

    private float alpha = 1.0f;

    /**
     * SameDiff constructor.
     */
    public MultiLoraMatmulBp(SameDiff sameDiff,
                             SDVariable input, SDVariable baseWeight,
                             SDVariable loraA, SDVariable loraB,
                             SDVariable adapterIds, SDVariable gradOut,
                             float alpha) {
        super(null, sameDiff,
            new SDVariable[]{input, baseWeight, loraA, loraB, adapterIds, gradOut}, false);
        this.alpha = alpha;
        addTArgument((double) alpha);
    }

    /**
     * INDArray constructor.
     *
     * The operation produces {@code INDArray[3] = {dInput, dLoraA, dLoraB}}.
     */
    public MultiLoraMatmulBp(INDArray input, INDArray baseWeight, INDArray loraA,
                             INDArray loraB, INDArray adapterIds, INDArray gradOut,
                             float alpha) {
        super(null,
            new INDArray[]{input, baseWeight, loraA, loraB, adapterIds, gradOut}, null);
        this.alpha = alpha;
        addTArgument((double) alpha);
    }

    /**
     * Eager convenience method.
     */
    public static INDArray[] exec(INDArray input, INDArray baseWeight, INDArray loraA,
                                  INDArray loraB, INDArray adapterIds, INDArray gradOut,
                                  float alpha) {
        MultiLoraMatmulBp op = new MultiLoraMatmulBp(
            input, baseWeight, loraA, loraB, adapterIds, gradOut, alpha);
        return Nd4j.exec(op);
    }

    @Override
    public String opName() {
        return "multi_lora_matmul_bp";
    }

    /**
     * multi_lora_matmul_bp (native generic/nn/multi_lora_matmul.cpp): per batch row b with
     * adapter a=adapterIds[b], intermediate[b,:]=input[b,:]@loraAWeights[a], step1[b,:]=
     * gradOut[b,:]@loraBWeights[a]^T, dX[b,:]=gradOut[b,:]@baseWeight^T + alpha*(step1[b,:]@
     * loraAWeights[a]^T), dLoraA[a] += alpha*(input[b,:]^T@step1[b,:]), dLoraB[a] += alpha*
     * (intermediate[b,:]^T@gradOut[b,:]). Vectorized here via gather(adapterIds) to pull each
     * row's adapter slice and broadcast-multiply+sum in place of the per-row matmuls (avoids
     * batched 3D matmul entirely); scatterAdd(adapterIds) - the exact dual of gather - routes
     * each row's second-order contribution back to its own adapter slot.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable input = arg(0);
        SDVariable baseWeight = arg(1);
        SDVariable loraAWeights = arg(2);
        SDVariable loraBWeights = arg(3);
        SDVariable adapterIds = arg(4);
        SDVariable gradOut = arg(5);
        SDVariable uX = gradient.get(0);
        SDVariable uLoraA = gradient.get(1);
        SDVariable uLoraB = gradient.get(2);

        double alphaVal = tArgs()[0];

        SDVariable bVec = sameDiff.reshape(sameDiff.sizeAt(input, 0), 1);
        SDVariable inFeaturesVec = sameDiff.reshape(sameDiff.sizeAt(input, 1), 1);
        SDVariable outFeaturesVec = sameDiff.reshape(sameDiff.sizeAt(baseWeight, 1), 1);
        SDVariable rankVec = sameDiff.reshape(sameDiff.sizeAt(loraAWeights, 2), 1);
        SDVariable oneVec = sameDiff.constant(Nd4j.createFromArray(1L));
        SDVariable shapeBI1 = sameDiff.concat(0, bVec, inFeaturesVec, oneVec);   // [B,I,1]
        SDVariable shapeB1O = sameDiff.concat(0, bVec, oneVec, outFeaturesVec); // [B,1,O]
        SDVariable shapeB1R = sameDiff.concat(0, bVec, oneVec, rankVec);        // [B,1,R]
        SDVariable shapeBR1 = sameDiff.concat(0, bVec, rankVec, oneVec);        // [B,R,1]
        SDVariable shapeBI = sameDiff.concat(0, bVec, inFeaturesVec);          // [B,I]
        SDVariable shapeBR = sameDiff.concat(0, bVec, rankVec);                // [B,R]
        SDVariable shapeBO = sameDiff.concat(0, bVec, outFeaturesVec);         // [B,O]

        SDVariable loraAG = sameDiff.gather(loraAWeights, adapterIds, 0);   // [B,I,R]
        SDVariable loraBG = sameDiff.gather(loraBWeights, adapterIds, 0);   // [B,R,O]
        SDVariable inputExp = input.reshape(shapeBI1);                      // [B,I,1]
        SDVariable gradOutExpO = gradOut.reshape(shapeB1O);                 // [B,1,O]

        SDVariable intermediate3 = inputExp.mul(loraAG);                    // [B,I,R]
        SDVariable intermediate = intermediate3.sum(false, 1);              // [B,R]
        SDVariable step1_3 = gradOutExpO.mul(loraBG);                       // [B,R,O]
        SDVariable step1 = step1_3.sum(false, 2);                           // [B,R]
        SDVariable step1ExpR = step1.reshape(shapeB1R);                     // [B,1,R]
        SDVariable intermediateExpR = intermediate.reshape(shapeBR1);       // [B,R,1]

        // dX = gradOut@baseWeight^T + dXLora
        SDVariable gGradOutFromBase = uX.mmul(null, baseWeight, MMulTranspose.allFalse());
        SDVariable gBaseWeight = uX.mmul(null, gradOut, new MMulTranspose(true, false, false));
        SDVariable gDXLora = uX;

        // dXLora = sum(step1ExpR*loraAG, axis=2)*alpha
        SDVariable gDXLora3 = gDXLora.reshape(shapeBI1).mul(alphaVal);
        SDVariable gStep1ExpRFromDXLora = gDXLora3.mul(loraAG).sum(true, 1);
        SDVariable gLoraAGFromDXLora = gDXLora3.mul(step1ExpR);

        // dLoraA = scatterAdd(zeros, adapterIds, alpha*inputExp*step1ExpR); backward of
        // scatterAdd w.r.t. its updates is gather with the same indices.
        SDVariable gDLoraADeltaPerRow = sameDiff.gather(uLoraA, adapterIds, 0);
        SDVariable gInputExpFromDLoraA = gDLoraADeltaPerRow.mul(step1ExpR).sum(true, 2).mul(alphaVal);
        SDVariable gStep1ExpRFromDLoraA = gDLoraADeltaPerRow.mul(inputExp).sum(true, 1).mul(alphaVal);

        // dLoraB = scatterAdd(zeros, adapterIds, alpha*intermediateExpR*gradOutExpO)
        SDVariable gDLoraBDeltaPerRow = sameDiff.gather(uLoraB, adapterIds, 0);
        SDVariable gIntermediateExpRFromDLoraB = gDLoraBDeltaPerRow.mul(gradOutExpO).sum(true, 2).mul(alphaVal);
        SDVariable gGradOutExpOFromDLoraB = gDLoraBDeltaPerRow.mul(intermediateExpR).sum(true, 1).mul(alphaVal);

        // intermediate has one consumer only (intermediateExpR -> dLoraB term)
        SDVariable gIntermediate = gIntermediateExpRFromDLoraB.reshape(shapeBR);

        // intermediate3 = inputExp*loraAG; intermediate = sum(intermediate3,axis=1)
        SDVariable gIntermediate3 = gIntermediate.reshape(shapeB1R);
        SDVariable gInputExpFromIntermediate = gIntermediate3.mul(loraAG).sum(true, 2);
        SDVariable gLoraAGFromIntermediate = gIntermediate3.mul(inputExp);

        SDVariable gInputExpTotal = gInputExpFromIntermediate.add(gInputExpFromDLoraA);
        SDVariable gInput = gInputExpTotal.reshape(shapeBI);

        SDVariable gStep1ExpRTotal = gStep1ExpRFromDXLora.add(gStep1ExpRFromDLoraA);
        SDVariable gStep1 = gStep1ExpRTotal.reshape(shapeBR);

        // step1_3 = gradOutExpO*loraBG; step1 = sum(step1_3,axis=2)
        SDVariable gStep1_3 = gStep1.reshape(shapeBR1);
        SDVariable gGradOutExpOFromStep1 = gStep1_3.mul(loraBG).sum(true, 1);
        SDVariable gLoraBG = gStep1_3.mul(gradOutExpO);

        SDVariable gLoraAGTotal = gLoraAGFromDXLora.add(gLoraAGFromIntermediate);
        SDVariable gLoraAWeights = sameDiff.scatterAdd(sameDiff.zerosLike(loraAWeights), adapterIds, gLoraAGTotal);
        SDVariable gLoraBWeights = sameDiff.scatterAdd(sameDiff.zerosLike(loraBWeights), adapterIds, gLoraBG);

        SDVariable gGradOutExpOTotal = gGradOutExpOFromDLoraB.add(gGradOutExpOFromStep1);
        SDVariable gGradOutFromExp = gGradOutExpOTotal.reshape(shapeBO);
        SDVariable gGradOut = gGradOutFromBase.add(gGradOutFromExp);

        SDVariable gAdapterIds = sameDiff.zerosLike(adapterIds);

        return Arrays.asList(gInput, gBaseWeight, gLoraAWeights, gLoraBWeights, gAdapterIds, gGradOut);
    }

    @Override
    public int getNumOutputs() {
        return 3;  // dInput, dLoraA, dLoraB
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 6,
            "Expected 6 input data types, got %s", inputDataTypes);
        DataType dt = inputDataTypes.get(0);
        return Arrays.asList(dt, dt, dt);
    }
}
