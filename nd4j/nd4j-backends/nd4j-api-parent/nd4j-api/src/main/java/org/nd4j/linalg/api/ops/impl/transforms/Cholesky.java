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

package org.nd4j.linalg.api.ops.impl.transforms;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiag;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiagPart;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Collections;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class Cholesky extends DynamicCustomOp {

    public Cholesky(INDArray input) {
        addInputArgument(input);
    }

    public Cholesky(SameDiff sameDiff, SDVariable sdInput) {
        super(sameDiff, new SDVariable[]{sdInput});
    }

    @Override
    public String opName() {
        return "cholesky";
    }

    @Override
    public String tensorflowName() {
        return "Cholesky";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // Standard Cholesky-decomposition adjoint (Murray, "Differentiation of the Cholesky
        // decomposition", 2016; identical formula used by PyTorch/TF/JAX). A = L L^T, L lower
        // triangular. Given Lbar (upstream gradient w.r.t. L):
        //   S = L^T @ Lbar
        //   Phi(S) = tril(S) with the diagonal halved
        //   Abar = L^-T @ Phi(S) @ L^-1, symmetrized (Abar+Abar^T)/2 since A is constrained symmetric
        SDVariable L = outputVariable();
        SDVariable lBar = f1.get(0);

        SDVariable s = sameDiff.transpose(L).mmul(lBar);
        SDVariable triuS1 = sameDiff.linalg().triu(s, 1);
        SDVariable trilS = s.sub(triuS1);
        SDVariable diagS = new MatrixDiagPart(sameDiff, trilS, false).outputs().get(0);
        SDVariable halfDiag = new MatrixDiag(sameDiff, diagS, false).outputs().get(0).mul(0.5);
        SDVariable phi = trilS.sub(halfDiag);

        SDVariable lInv = sameDiff.math().matrixInverse(L);
        SDVariable lInvT = sameDiff.transpose(lInv);
        SDVariable abarTmp = lInvT.mmul(phi).mmul(lInv);
        SDVariable abarSym = abarTmp.add(sameDiff.transpose(abarTmp)).mul(0.5);
        // cholesky reads only the lower triangle (i >= j) of A, so dL/dA is 0 on the strict upper
        // triangle, abarSym on the diagonal, and 2*abarSym on the strict lower triangle (which also
        // reproduces abarSym identically when composed with A = (X + X^T)/2).
        SDVariable abarTril = abarSym.sub(sameDiff.linalg().triu(abarSym, 1));
        SDVariable abarDiag = new MatrixDiag(sameDiff,
                new MatrixDiagPart(sameDiff, abarSym, false).outputs().get(0), false).outputs().get(0);
        SDVariable abar = abarTril.mul(2.0).sub(abarDiag);
        return Collections.singletonList(abar);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 1, "Expected exactly 1 input datatypes for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
