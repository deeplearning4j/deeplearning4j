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
 * LoKr (Low-Rank Kronecker Product) fused matrix multiplication operation.
 * <p>
 * Computes: output = input @ weight^T + scaling * input @ (C ⊗ (B @ A))^T
 * <p>
 * where ⊗ is the Kronecker product. LoKr uses a Kronecker factorization
 * to efficiently represent weight updates with a controllable trade-off
 * between parameter count and expressiveness.
 * <p>
 * Input shapes:
 * <ul>
 *   <li>input: [batch, in_features]</li>
 *   <li>weight: [out_features, in_features] (frozen base weight)</li>
 *   <li>lokrC: [f1, f2] (Kronecker factor)</li>
 *   <li>lokrA: [dim, d2] (low-rank decomposition)</li>
 *   <li>lokrB: [d1, dim] (low-rank decomposition)</li>
 * </ul>
 * <p>
 * where f1 * d1 = out_features and f2 * d2 = in_features
 * <p>
 * Output shape: [batch, out_features]
 *
 * @author Adam Gibson
 * @see LoraMatMul
 * @see LohaMatMul
 */
@NoArgsConstructor
public class LokrMatMul extends DynamicCustomOp {

    private double scaling = 1.0;
    private boolean transposeWeight = true;
    private double dropout = 0.0;
    private int factor1 = -1;  // Kronecker factor dimension 1
    private int factor2 = -1;  // Kronecker factor dimension 2

    public LokrMatMul(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                      @NonNull SDVariable weight, @NonNull SDVariable lokrC,
                      @NonNull SDVariable lokrA, @NonNull SDVariable lokrB,
                      double scaling, int factor1, int factor2) {
        super(null, sameDiff, new SDVariable[]{input, weight, lokrC, lokrA, lokrB}, false);
        this.scaling = scaling;
        this.factor1 = factor1;
        this.factor2 = factor2;
        addTArgument(scaling, dropout);
        addIArgument(factor1, factor2);
        addBArgument(transposeWeight);
    }

    public LokrMatMul(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                      @NonNull SDVariable weight, @NonNull SDVariable lokrC,
                      @NonNull SDVariable lokrA, @NonNull SDVariable lokrB,
                      double scaling, int factor1, int factor2, double dropout) {
        super(null, sameDiff, new SDVariable[]{input, weight, lokrC, lokrA, lokrB}, false);
        this.scaling = scaling;
        this.factor1 = factor1;
        this.factor2 = factor2;
        this.dropout = dropout;
        addTArgument(scaling, dropout);
        addIArgument(factor1, factor2);
        addBArgument(transposeWeight);
    }

    public LokrMatMul(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                      @NonNull SDVariable weight, @NonNull SDVariable lokrC,
                      @NonNull SDVariable lokrA, @NonNull SDVariable lokrB,
                      int factor1, int factor2, double scaling, boolean transposeWeight) {
        super(null, sameDiff, new SDVariable[]{input, weight, lokrC, lokrA, lokrB}, false);
        this.scaling = scaling;
        this.factor1 = factor1;
        this.factor2 = factor2;
        this.transposeWeight = transposeWeight;
        addTArgument(scaling, dropout);
        addIArgument(factor1, factor2);
        addBArgument(transposeWeight);
    }

    public LokrMatMul(@NonNull INDArray input, @NonNull INDArray weight,
                      @NonNull INDArray lokrC, @NonNull INDArray lokrA,
                      @NonNull INDArray lokrB, int factor1, int factor2,
                      double scaling, boolean transposeWeight) {
        super(null, new INDArray[]{input, weight, lokrC, lokrA, lokrB}, null);
        this.scaling = scaling;
        this.factor1 = factor1;
        this.factor2 = factor2;
        this.transposeWeight = transposeWeight;
        addTArgument(scaling, dropout);
        addIArgument(factor1, factor2);
        addBArgument(transposeWeight);
    }

    public LokrMatMul(@NonNull INDArray input, @NonNull INDArray weight,
                      @NonNull INDArray lokrC, @NonNull INDArray lokrA,
                      @NonNull INDArray lokrB, double scaling,
                      int factor1, int factor2, INDArray output) {
        super(null, new INDArray[]{input, weight, lokrC, lokrA, lokrB},
              output == null ? null : new INDArray[]{output});
        this.scaling = scaling;
        this.factor1 = factor1;
        this.factor2 = factor2;
        addTArgument(scaling, dropout);
        addIArgument(factor1, factor2);
        addBArgument(transposeWeight);
    }

    @Override
    public String opName() {
        return "lokr_matmul";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable grad = gradients.get(0); // [batch, out_features]

        SDVariable input = arg(0);   // [batch, in_features]
        SDVariable weight = arg(1);  // [out_features, in_features]
        SDVariable lokrC = arg(2);   // [f1, f2]
        SDVariable lokrA = arg(3);   // [dim, d2]
        SDVariable lokrB = arg(4);   // [d1, dim]

        // lokr_matmul_bp computes the Kronecker-product gradients and honours transposeWeight
        // the same way the forward does.
        LokrMatMulBp bp = new LokrMatMulBp(sameDiff, input, weight, lokrC, lokrA, lokrB, grad,
                scaling, factor1, factor2, transposeWeight);
        SDVariable[] grads = bp.outputVariables();
        return Arrays.asList(grads[0], grads[1], grads[2], grads[3], grads[4]);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 5,
            "Expected 5 input data types, got %s", inputDataTypes);
        // The type-promotion join of the floating input types, so no floating input is narrowed; the default
        // floating point type when no input is floating. Every input is converted to it (lokr_matmul.cpp)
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
        return "LokrMatMul";
    }

    @Override
    public String onnxName() {
        return "LokrMatMul";
    }
}
