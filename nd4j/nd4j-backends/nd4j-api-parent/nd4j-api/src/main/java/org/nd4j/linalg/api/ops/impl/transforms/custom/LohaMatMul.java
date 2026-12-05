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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * LoHa (Low-Rank Hadamard Product) fused matrix multiplication operation.
 * <p>
 * Computes: output = input @ weight^T + scaling * input @ ((B1 @ A1) ⊙ (B2 @ A2))^T
 * <p>
 * where ⊙ is the Hadamard (element-wise) product. LoHa uses two low-rank decompositions
 * whose Hadamard product can represent higher effective ranks. With dimension d,
 * the effective rank can be up to d².
 * <p>
 * Input shapes:
 * <ul>
 *   <li>input: [batch, in_features]</li>
 *   <li>weight: [out_features, in_features] (frozen base weight)</li>
 *   <li>lohaA1: [dim, in_features] (trainable)</li>
 *   <li>lohaB1: [out_features, dim] (trainable)</li>
 *   <li>lohaA2: [dim, in_features] (trainable)</li>
 *   <li>lohaB2: [out_features, dim] (trainable)</li>
 * </ul>
 * <p>
 * Output shape: [batch, out_features]
 *
 * @author Adam Gibson
 * @see LoraMatMul
 */
@NoArgsConstructor
public class LohaMatMul extends DynamicCustomOp {

    private double scaling = 1.0;
    private boolean transposeWeight = true;
    private double dropout = 0.0;

    public LohaMatMul(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                      @NonNull SDVariable weight, @NonNull SDVariable lohaA1,
                      @NonNull SDVariable lohaB1, @NonNull SDVariable lohaA2,
                      @NonNull SDVariable lohaB2, double scaling) {
        super(null, sameDiff, new SDVariable[]{input, weight, lohaA1, lohaB1, lohaA2, lohaB2}, false);
        this.scaling = scaling;
        addTArgument(scaling, dropout);
        addBArgument(transposeWeight);
    }

    public LohaMatMul(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                      @NonNull SDVariable weight, @NonNull SDVariable lohaA1,
                      @NonNull SDVariable lohaB1, @NonNull SDVariable lohaA2,
                      @NonNull SDVariable lohaB2, double scaling, double dropout) {
        super(null, sameDiff, new SDVariable[]{input, weight, lohaA1, lohaB1, lohaA2, lohaB2}, false);
        this.scaling = scaling;
        this.dropout = dropout;
        addTArgument(scaling, dropout);
        addBArgument(transposeWeight);
    }

    public LohaMatMul(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                      @NonNull SDVariable weight, @NonNull SDVariable lohaA1,
                      @NonNull SDVariable lohaB1, @NonNull SDVariable lohaA2,
                      @NonNull SDVariable lohaB2, double scaling, boolean transposeWeight) {
        super(null, sameDiff, new SDVariable[]{input, weight, lohaA1, lohaB1, lohaA2, lohaB2}, false);
        this.scaling = scaling;
        this.transposeWeight = transposeWeight;
        addTArgument(scaling, dropout);
        addBArgument(transposeWeight);
    }

    public LohaMatMul(@NonNull INDArray input, @NonNull INDArray weight,
                      @NonNull INDArray lohaA1, @NonNull INDArray lohaB1,
                      @NonNull INDArray lohaA2, @NonNull INDArray lohaB2,
                      double scaling, boolean transposeWeight) {
        super(null, new INDArray[]{input, weight, lohaA1, lohaB1, lohaA2, lohaB2}, null);
        this.scaling = scaling;
        this.transposeWeight = transposeWeight;
        addTArgument(scaling, dropout);
        addBArgument(transposeWeight);
    }

    public LohaMatMul(@NonNull INDArray input, @NonNull INDArray weight,
                      @NonNull INDArray lohaA1, @NonNull INDArray lohaB1,
                      @NonNull INDArray lohaA2, @NonNull INDArray lohaB2,
                      double scaling, INDArray output) {
        super(null, new INDArray[]{input, weight, lohaA1, lohaB1, lohaA2, lohaB2},
              output == null ? null : new INDArray[]{output});
        this.scaling = scaling;
        addTArgument(scaling, dropout);
        addBArgument(transposeWeight);
    }

    @Override
    public String opName() {
        return "loha_matmul";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable grad = gradients.get(0); // [batch, out_features]

        SDVariable input = arg(0);   // [batch, in_features]
        SDVariable weight = arg(1);  // [out_features, in_features]
        SDVariable lohaA1 = arg(2);  // [dim, in_features]
        SDVariable lohaB1 = arg(3);  // [out_features, dim]
        SDVariable lohaA2 = arg(4);  // [dim, in_features]
        SDVariable lohaB2 = arg(5);  // [out_features, dim]

        // loha_matmul_bp implements the exact criss-cross gradient (gradProd1 couples through
        // prod2, gradProd2 through prod1) and honours transposeWeight the same way the forward
        // does.
        LohaMatMulBp bp = new LohaMatMulBp(sameDiff, input, weight, lohaA1, lohaB1, lohaA2, lohaB2,
                grad, scaling, transposeWeight);
        SDVariable[] grads = bp.outputVariables();
        return Arrays.asList(grads[0], grads[1], grads[2], grads[3], grads[4], grads[5]);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 6,
            "Expected 6 input data types, got %s", inputDataTypes);
        // The type-promotion join of the floating input types, so no floating input is narrowed; the default
        // floating point type when no input is floating. Every input is converted to it (loha_matmul.cpp)
        // FP8 operands alone join to FP8, which the floating-only output does not admit: native gives HALF
        // (JoinedFloatingOutputType).
        return Collections.singletonList(JoinedFloatingOutputType.of(inputDataTypes));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public String tensorflowName() {
        return "LohaMatMul";
    }

    @Override
    public String onnxName() {
        return "LohaMatMul";
    }
}
