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
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.List;

/**
 * Backpropagation op for LoKr (Low-Rank Kronecker Product) fused matrix multiplication.
 * <p>
 * Computes gradients for all trainable parameters of the LoKr forward pass.
 * <p>
 * Inputs:
 * <ul>
 *   <li>input: [batch, in_features]</li>
 *   <li>weight: [out_features, in_features] (base model weight; freezing is a training-time
 *       concern, not an op-level one - this op returns its true gradient)</li>
 *   <li>lokrC: [f1, f2] (Kronecker factor)</li>
 *   <li>lokrA: [dim, d2] (low-rank decomposition)</li>
 *   <li>lokrB: [d1, dim] (low-rank decomposition)</li>
 *   <li>dLdOut: [batch, out_features] (upstream gradient)</li>
 * </ul>
 * <p>
 * Outputs (5 gradients):
 * <ul>
 *   <li>dLdInput: [batch, in_features]</li>
 *   <li>dLdWeight: [out_features, in_features]</li>
 *   <li>dLdLokrC: [f1, f2]</li>
 *   <li>dLdLokrA: [dim, d2]</li>
 *   <li>dLdLokrB: [d1, dim]</li>
 * </ul>
 *
 * @author Adam Gibson
 * @see LokrMatMul
 */
@NoArgsConstructor
public class LokrMatMulBp extends DynamicCustomOp {

    private double scaling = 1.0;
    private boolean transposeWeight = true;
    private int factor1 = -1;
    private int factor2 = -1;

    public LokrMatMulBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                        @NonNull SDVariable weight, @NonNull SDVariable lokrC,
                        @NonNull SDVariable lokrA, @NonNull SDVariable lokrB,
                        @NonNull SDVariable dLdOut, double scaling,
                        int factor1, int factor2) {
        super(null, sameDiff, new SDVariable[]{input, weight, lokrC, lokrA, lokrB, dLdOut}, false);
        this.scaling = scaling;
        this.factor1 = factor1;
        this.factor2 = factor2;
        addTArgument(scaling);
        addIArgument(factor1, factor2);
        addBArgument(transposeWeight);
    }

    public LokrMatMulBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input,
                        @NonNull SDVariable weight, @NonNull SDVariable lokrC,
                        @NonNull SDVariable lokrA, @NonNull SDVariable lokrB,
                        @NonNull SDVariable dLdOut, double scaling,
                        int factor1, int factor2, boolean transposeWeight) {
        super(null, sameDiff, new SDVariable[]{input, weight, lokrC, lokrA, lokrB, dLdOut}, false);
        this.scaling = scaling;
        this.factor1 = factor1;
        this.factor2 = factor2;
        this.transposeWeight = transposeWeight;
        addTArgument(scaling);
        addIArgument(factor1, factor2);
        addBArgument(transposeWeight);
    }

    public LokrMatMulBp(@NonNull INDArray input, @NonNull INDArray weight,
                        @NonNull INDArray lokrC, @NonNull INDArray lokrA,
                        @NonNull INDArray lokrB, @NonNull INDArray dLdOut,
                        double scaling, int factor1, int factor2) {
        super(null, new INDArray[]{input, weight, lokrC, lokrA, lokrB, dLdOut}, null);
        this.scaling = scaling;
        this.factor1 = factor1;
        this.factor2 = factor2;
        addTArgument(scaling);
        addIArgument(factor1, factor2);
        addBArgument(transposeWeight);
    }

    @Override
    public String opName() {
        return "lokr_matmul_bp";
    }

    /**
     * lokr_matmul_bp (native generic/nn/lokr_matmul.cpp): dLdInput = BASE(dOut,weight) +
     * scaling*(dOut@lokrDelta), where BASE branches on transposeWeight exactly like the forward
     * (dOut@weight when transposeWeight, dOut@weight^T otherwise) and lokrDelta is the Kronecker
     * product lokrC (x) (lokrB@lokrA) built via reshape+broadcast-multiply+permute+reshape.
     * dLdWeight = dOut^T@input (transposeWeight) or input^T@dOut (otherwise), independent of the
     * Kronecker chain below. dLdLokrDeltaFwd = scaling*(dOut^T@input) feeds the SAME
     * reshape/permute/broadcast-multiply chain in reverse to produce dLdLokrC/dLdLokrA/dLdLokrB
     * (the native op's own real Kronecker-product gradients - no longer hardcoded zeros), so a
     * second differentiation pass must flow through that chain too: dLdLokrA/dLdLokrB each pick
     * up a direct term from their own output (O3/O4) plus an indirect term through the shared
     * "ba = lokrB@lokrA" node, and dLdInput's own upstream sensitivity now reaches "input" (via
     * dLdLokrDeltaFwd) even though dLdInput's own value never read input by value. dLdWeight's
     * own upstream gradient (uWeight) adds a direct term to dOut and input, alongside (and
     * independent of) the Kronecker-chain terms above.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable input = arg(0);
        SDVariable weight = arg(1);
        SDVariable lokrC = arg(2);
        SDVariable lokrA = arg(3);
        SDVariable lokrB = arg(4);
        SDVariable dOut = arg(5);
        SDVariable uInput = gradient.get(0);
        SDVariable uWeight = gradient.get(1);
        SDVariable uLokrC = gradient.get(2);
        SDVariable uLokrA = gradient.get(3);
        SDVariable uLokrB = gradient.get(4);

        SDVariable d1Vec = sameDiff.reshape(sameDiff.sizeAt(lokrB, 0), 1);
        SDVariable d2Vec = sameDiff.reshape(sameDiff.sizeAt(lokrA, 1), 1);
        SDVariable oneVec = sameDiff.constant(Nd4j.createFromArray(1L));
        SDVariable factor1Vec = sameDiff.constant(Nd4j.createFromArray((long) factor1));
        SDVariable factor2Vec = sameDiff.constant(Nd4j.createFromArray((long) factor2));
        SDVariable baReshapedShape = sameDiff.concat(0, oneVec, oneVec, d1Vec, d2Vec);
        SDVariable baShape = sameDiff.concat(0, d1Vec, d2Vec);
        SDVariable permutedShape = sameDiff.concat(0, factor1Vec, d1Vec, factor2Vec, d2Vec);

        SDVariable ba = lokrB.mmul(null, lokrA, MMulTranspose.allFalse());
        SDVariable baReshaped = ba.reshape(baReshapedShape);
        SDVariable cReshaped = lokrC.reshape((long) factor1, (long) factor2, 1, 1);
        SDVariable kronecker = baReshaped.mul(cReshaped);
        SDVariable permuted = kronecker.permute(0, 2, 1, 3);
        SDVariable lokrDelta = permuted.reshape(weight.shape());

        // dLdLokrDeltaFwd = scaling*(dOut^T@input): the native bp's own forward computation of
        // the Kronecker-delta sensitivity that it differentiates again to produce O2/O3/O4 below.
        SDVariable dLdLokrDeltaFwd = dOut.mmul(null, input, new MMulTranspose(true, false, false)).mul(scaling);
        SDVariable permutedGradFwd = dLdLokrDeltaFwd.reshape(permutedShape);
        SDVariable kroneckerGradFwd = permutedGradFwd.permute(0, 2, 1, 3);
        SDVariable baGradReshapedFwd = kroneckerGradFwd.mul(cReshaped).sum(true, 0, 1);
        SDVariable baGradFwd = baGradReshapedFwd.reshape(baShape);
        SDVariable cGradReshapedFwd = kroneckerGradFwd.mul(baReshaped).sum(true, 2, 3);
        // O2 = reshape(cGradReshapedFwd, [f1,f2]); O3 = lokrB^T@baGradFwd; O4 = baGradFwd@lokrA^T

        // ---- reverse through O3, O4 ----
        SDVariable gLokrBFromO3 = baGradFwd.mmul(null, uLokrA, new MMulTranspose(false, true, false));
        SDVariable gBaGradFwdFromO3 = lokrB.mmul(null, uLokrA, MMulTranspose.allFalse());
        SDVariable gBaGradFwdFromO4 = uLokrB.mmul(null, lokrA, MMulTranspose.allFalse());
        SDVariable gLokrAFromO4 = uLokrB.mmul(null, baGradFwd, new MMulTranspose(true, false, false));
        SDVariable gBaGradFwd = gBaGradFwdFromO3.add(gBaGradFwdFromO4);

        // ---- reverse through O2 = reshape(cGradReshapedFwd, [f1,f2]) ----
        SDVariable gCGradReshapedFwd = uLokrC.reshape((long) factor1, (long) factor2, 1, 1);

        // cGradReshapedFwd = sum_{2,3}(kroneckerGradFwd * baReshaped)
        SDVariable gKroneckerGradFromCG = gCGradReshapedFwd.mul(baReshaped);
        SDVariable gBaReshapedFromCG = gCGradReshapedFwd.mul(kroneckerGradFwd).sum(true, 0, 1);

        // baGradFwd = reshape(sum_{0,1}(kroneckerGradFwd * cReshaped), [d1,d2])
        SDVariable gBaGradReshapedFwd = gBaGradFwd.reshape(baReshapedShape);
        SDVariable gKroneckerGradFromBG = gBaGradReshapedFwd.mul(cReshaped);
        SDVariable gCReshapedFromBG = gBaGradReshapedFwd.mul(kroneckerGradFwd).sum(true, 2, 3);

        SDVariable gKroneckerGradFwd = gKroneckerGradFromCG.add(gKroneckerGradFromBG);
        // kroneckerGradFwd = permute(permutedGradFwd, [0,2,1,3]) (self-inverse)
        SDVariable gPermutedGradFwd = gKroneckerGradFwd.permute(0, 2, 1, 3);
        // permutedGradFwd = reshape(dLdLokrDeltaFwd, permutedShape)
        SDVariable gDLdLokrDeltaFwd = gPermutedGradFwd.reshape(weight.shape());

        // dLdWeight = dOut^T@input (transposeWeight) or input^T@dOut (otherwise), independent of
        // the Kronecker chain; propagate its upstream gradient uWeight into dOut/input.
        SDVariable gInputFromWeightOut;
        SDVariable gDOutFromWeightOut;
        if (transposeWeight) {
            gInputFromWeightOut = dOut.mmul(null, uWeight, MMulTranspose.allFalse());
            gDOutFromWeightOut = input.mmul(null, uWeight, new MMulTranspose(false, true, false));
        } else {
            gInputFromWeightOut = dOut.mmul(null, uWeight, new MMulTranspose(false, true, false));
            gDOutFromWeightOut = input.mmul(null, uWeight, MMulTranspose.allFalse());
        }

        // dLdLokrDeltaFwd = scaling*(dOut^T@input)
        SDVariable gDOutFromDLDF = input.mmul(null, gDLdLokrDeltaFwd, new MMulTranspose(false, true, false)).mul(scaling);
        SDVariable gInput = dOut.mmul(null, gDLdLokrDeltaFwd, MMulTranspose.allFalse()).mul(scaling)
                .add(gInputFromWeightOut);

        // ---- O0 = dLdInput = BASE(dOut,weight) + scaling*(dOut@lokrDelta) ----
        SDVariable gWeight;
        SDVariable gDOutFromO0Base;
        if (transposeWeight) {
            gWeight = dOut.mmul(null, uInput, new MMulTranspose(true, false, false));
            gDOutFromO0Base = uInput.mmul(null, weight, new MMulTranspose(false, true, false));
        } else {
            gWeight = uInput.mmul(null, dOut, new MMulTranspose(true, false, false));
            gDOutFromO0Base = uInput.mmul(null, weight, MMulTranspose.allFalse());
        }
        SDVariable gDOutFromO0Lokr = uInput.mmul(null, lokrDelta, new MMulTranspose(false, true, false)).mul(scaling);
        SDVariable gLokrDeltaFromO0 = dOut.mmul(null, uInput, new MMulTranspose(true, false, false)).mul(scaling);

        SDVariable gPermutedFromO0 = gLokrDeltaFromO0.reshape(permutedShape);
        SDVariable gKroneckerFromO0 = gPermutedFromO0.permute(0, 2, 1, 3);
        SDVariable gBaReshapedFromO0 = gKroneckerFromO0.mul(cReshaped).sum(true, 0, 1);
        SDVariable gCReshapedFromO0 = gKroneckerFromO0.mul(baReshaped).sum(true, 2, 3);

        SDVariable gBaReshapedTotal = gBaReshapedFromCG.add(gBaReshapedFromO0);
        SDVariable gCReshapedTotal = gCReshapedFromBG.add(gCReshapedFromO0);

        SDVariable gBaTotal = gBaReshapedTotal.reshape(baShape);
        SDVariable gLokrC = gCReshapedTotal.reshape((long) factor1, (long) factor2);

        SDVariable gLokrBFromBa = gBaTotal.mmul(null, lokrA, new MMulTranspose(false, true, false));
        SDVariable gLokrAFromBa = lokrB.mmul(null, gBaTotal, new MMulTranspose(true, false, false));

        SDVariable gLokrB = gLokrBFromO3.add(gLokrBFromBa);
        SDVariable gLokrA = gLokrAFromO4.add(gLokrAFromBa);
        SDVariable gDOut = gDOutFromO0Base.add(gDOutFromO0Lokr).add(gDOutFromDLDF).add(gDOutFromWeightOut);

        return Arrays.asList(gInput, gWeight, gLokrC, gLokrA, gLokrB, gDOut);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 6,
            "Expected 6 input data types, got %s", inputDataTypes);
        // Gradient i is operand i's: that type when the floating-only outputs admit it, otherwise the operands' joined
        // floating type (lokr_matmul_bp's shape function, widened_gradient_operands.h).
        return JoinedFloatingOutputType.gradientsOf(inputDataTypes, 5);
    }

    @Override
    public int getNumOutputs() {
        return 5;
    }
}
