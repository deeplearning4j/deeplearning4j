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
 * Backprop op for {@link GgmlQMatMulLora}.
 *
 * <p>Computes gradients for the three trainable quantities:
 * <pre>
 *   dActivations  = gradOut @ dequant(W) + scaling * (gradOut @ loraB) @ loraA   // [M,K] / [B,S,K]
 *   dLoraA        = scaling * (gradOut @ loraB)ᵀ @ A_flat                          // [rank,K]
 *   dLoraB        = scaling * gradOutᵀ @ (A_flat @ loraAᵀ)                         // [N,rank]
 * </pre>
 * Packed weight is CONSTANT: its gradient is never computed here.
 *
 * <b>Inputs (positional):</b>
 * <ol>
 *   <li>activations   — [M,K] or [B,S,K]</li>
 *   <li>packedWeights — INT8 rank-1 byte buffer (frozen)</li>
 *   <li>loraA         — [rank, K]</li>
 *   <li>loraB         — [N, rank]</li>
 *   <li>gradOut       — upstream gradient [M,N] or [B,S,N]</li>
 * </ol>
 *
 * <b>Float args:</b>
 * <ol>
 *   <li>scaling — LoRA scaling factor</li>
 * </ol>
 *
 * <b>Integer args:</b>
 * <ol>
 *   <li>quantType (4=Q8_0, 8=Q4_K, 10=Q6_K)</li>
 *   <li>N</li>
 *   <li>K</li>
 * </ol>
 *
 * <b>Outputs:</b> [dActivations, dLoraA, dLoraB]
 */
public class GgmlQMatMulLoraBp extends DynamicCustomOp {

    public GgmlQMatMulLoraBp() {
        // no-arg for serialisation
    }

    /**
     * SameDiff constructor.
     */
    public GgmlQMatMulLoraBp(SameDiff sd,
                              SDVariable activations, SDVariable packedWeights,
                              SDVariable loraA, SDVariable loraB, SDVariable gradOut,
                              double scaling, int quantType, long N, long K) {
        super(null, sd, new SDVariable[]{activations, packedWeights, loraA, loraB, gradOut});
        addTArgument(scaling);
        addIArgument(quantType, N, K);
    }

    /**
     * Eager convenience method.
     *
     * @return INDArray[3] = {dActivations, dLoraA, dLoraB}
     */
    public static INDArray[] exec(INDArray activations, INDArray packedWeights,
                                  INDArray loraA, INDArray loraB, INDArray gradOut,
                                  double scaling, int quantType, long N, long K) {
        Preconditions.checkArgument(GgmlQMatMul.isSupportedType(quantType),
            "GgmlQMatMulLoraBp: unsupported quantType %s", quantType);

        GgmlQMatMulLoraBp op = new GgmlQMatMulLoraBp();
        op.addInputArgument(activations, packedWeights, loraA, loraB, gradOut);
        op.addTArgument(scaling);
        op.addIArgument(quantType, N, K);
        return Nd4j.exec(op);
    }

    @Override
    public String opName() {
        return "ggml_qmatmul_lora_bp";
    }

    /**
     * ggml_qmatmul_lora_bp (native generic/nn/ggml_qmatmul_lora.cpp): with temp=gradOut@loraB,
     * actLoraOut=activations@loraA^T: dActivations = gradOut@dequant(W) + scaling*(temp@loraA),
     * dLoraA = scaling*(temp^T@activations), dLoraB = scaling*(gradOut^T@actLoraOut) (packed
     * weight is frozen, no dW output). The gradOut@dequant(W) term and its own adjoint reuse
     * GgmlQMatMulBp/GgmlQMatMul exactly as in GgmlQMatMulBp's own doDiff - no dequantize
     * primitive is needed.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable activations = arg(0);
        SDVariable packedWeights = arg(1);
        SDVariable loraA = arg(2);
        SDVariable loraB = arg(3);
        SDVariable gradOut = arg(4);
        SDVariable uActivations = gradient.get(0);
        SDVariable uLoraA = gradient.get(1);
        SDVariable uLoraB = gradient.get(2);

        // Every output of this op carries the activations' dtype, so its own adjoints are formed in
        // that dtype: an upstream sensitivity in another dtype (a DOUBLE loss seed on a FLOAT graph)
        // is converted explicitly so the ggml_qmatmul base term and the mmul terms share one storage.
        DataType adjointType = activations.dataType();
        if (uActivations.dataType() != adjointType) {
            uActivations = uActivations.castTo(adjointType);
        }
        if (uLoraA.dataType() != adjointType) {
            uLoraA = uLoraA.castTo(adjointType);
        }
        if (uLoraB.dataType() != adjointType) {
            uLoraB = uLoraB.castTo(adjointType);
        }

        double scaling = tArgs()[0];
        long[] iArgsArr = iArgs();
        int quantType = (int) iArgsArr[0];
        long n = iArgsArr[1];
        long k = iArgsArr[2];

        SDVariable temp = gradOut.mmul(null, loraB, MMulTranspose.allFalse());
        SDVariable actLoraOut = activations.mmul(null, loraA, new MMulTranspose(false, true, false));

        // dActivations' base term = gradOut@dequant(W)
        SDVariable gGradOutFromDABase = new GgmlQMatMul(sameDiff, uActivations, packedWeights,
                quantType, n, k, GGMLDequantize.outputCode(adjointType)).outputVariable();

        // dLoraA = scaling*(temp^T@activations)
        SDVariable gTempFromDLoraA = activations.mmul(null, uLoraA, new MMulTranspose(false, true, false)).mul(scaling);
        SDVariable gActivationsFromDLoraA = temp.mmul(null, uLoraA, MMulTranspose.allFalse()).mul(scaling);

        // dLoraB = scaling*(gradOut^T@actLoraOut)
        SDVariable gGradOutFromDLoraB = actLoraOut.mmul(null, uLoraB, new MMulTranspose(false, true, false)).mul(scaling);
        SDVariable gActLoraOut = gradOut.mmul(null, uLoraB, MMulTranspose.allFalse()).mul(scaling);

        // actLoraOut = activations@loraA^T
        SDVariable gActivationsFromActLoraOut = gActLoraOut.mmul(null, loraA, MMulTranspose.allFalse());
        SDVariable gLoraAFromActLoraOut = gActLoraOut.mmul(null, activations, new MMulTranspose(true, false, false));

        // dActivations' lora term = scaling*(temp@loraA)
        SDVariable gTempFromDA = uActivations.mmul(null, loraA, new MMulTranspose(false, true, false)).mul(scaling);
        SDVariable gLoraAFromDA = temp.mmul(null, uActivations, new MMulTranspose(true, false, false)).mul(scaling);

        SDVariable gTemp = gTempFromDLoraA.add(gTempFromDA);

        // temp = gradOut@loraB
        SDVariable gGradOutFromTemp = gTemp.mmul(null, loraB, new MMulTranspose(false, true, false));
        SDVariable gLoraBFromTemp = gradOut.mmul(null, gTemp, new MMulTranspose(true, false, false));

        SDVariable gActivations = gActivationsFromDLoraA.add(gActivationsFromActLoraOut);
        SDVariable gLoraA = gLoraAFromActLoraOut.add(gLoraAFromDA);
        SDVariable gLoraB = gLoraBFromTemp;
        SDVariable gGradOut = gGradOutFromDABase.add(gGradOutFromDLoraB).add(gGradOutFromTemp);

        return Arrays.asList(gActivations, sameDiff.zerosLike(packedWeights), gLoraA, gLoraB, gGradOut);
    }

    @Override
    public int getNumOutputs() {
        return 3;  // dActivations, dLoraA, dLoraB
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 5,
            "Expected 5 input data types, got %s", inputDataTypes);
        // All gradients share the activation dtype (input 0)
        DataType dt = inputDataTypes.get(0);
        return Arrays.asList(dt, dt, dt);
    }
}
