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

package org.nd4j.linalg.api.ops.custom;

import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiag;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiagPart;

import java.util.Arrays;
import java.util.List;

public class Eig extends DynamicCustomOp {
    public Eig() {
    }

    public Eig(SameDiff sameDiff, SDVariable arg) {
        super(sameDiff, arg);
    }

    public Eig(SameDiff sameDiff, SDVariable[] args) {
        super(null, sameDiff, args);
    }



    public Eig(INDArray[] inputs, INDArray[] outputs, List<Double> tArguments, long[] iArguments) {
        super(null, inputs, outputs, tArguments, iArguments);
    }

    public Eig(INDArray[] inputs, INDArray[] outputs, List<Double> tArguments, List<Long> iArguments) {
        super(null, inputs, outputs, tArguments, iArguments);
    }

    public Eig(INDArray[] inputs, INDArray[] outputs) {
        super(null, inputs, outputs);
    }

    public Eig(INDArray input) {
        this(new INDArray[]{input},null);
    }


    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // eig returns: eigenvalues [n] and eigenvectors [n, n], both same dtype as input
        DataType type = inputDataTypes.get(0);
        return Arrays.asList(type, type);
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // General real eigendecomposition gradient (A = V diag(lambda) V^-1), derived from the
        // native {N,2}/{N,N,2} layout where V's COLUMNS are the eigenvectors (libnd4j/include/
        // helpers/EigenValsAndVecs.h: "_Vecs ... whose columns are the eigenvectors"); cross-checked
        // by hand against a 2x2 first-order perturbation. M := V^-1 dA V has diag_i = dlambda_i and
        // off-diagonal (i!=j) M_ij = dC_ij*(lambda_j-lambda_i), where dC := V^-1 dV is UNCONSTRAINED
        // (no orthogonality, unlike SVD/U,V), so the reverse-mode adjoint of that per-entry scalar
        // relation is simply Mbar = diag(lambdaBar) + F o (V^T @ Vbar), F_ij = 1/(lambda_j-lambda_i)
        // (0 on the diagonal: V's column scaling is a gauge freedom that never affects A, so no
        // gradient can or should flow back through it), and Abar = V^-T @ Mbar @ V^T. Only the real
        // channel (index 0 of the trailing size-2 axis) is used; callers must keep the imaginary
        // channel's upstream gradient at zero, which holds for any real input whose spectrum is real.
        SDVariable lambdaGrad = f1.get(0).get(SDIndex.all(), SDIndex.point(0));
        SDVariable vGrad = f1.get(1).get(SDIndex.all(), SDIndex.all(), SDIndex.point(0));

        SDVariable[] outs = outputVariables();
        SDVariable lambda = outs[0].get(SDIndex.all(), SDIndex.point(0));
        SDVariable V = outs[1].get(SDIndex.all(), SDIndex.all(), SDIndex.point(0));

        SDVariable lambdaRow = lambda.reshape(1, -1);
        SDVariable lambdaCol = lambda.reshape(-1, 1);
        SDVariable diff = lambdaRow.sub(lambdaCol); // (i,j) = lambda_j - lambda_i

        SDVariable onesN = sameDiff.onesLike(lambda);
        SDVariable eyeN = new MatrixDiag(sameDiff, onesN, false).outputs().get(0);
        SDVariable fPlusEye = sameDiff.math().reciprocal(diff.add(eyeN));
        SDVariable F = fPlusEye.sub(eyeN);

        SDVariable vInvT = sameDiff.transpose(sameDiff.math().matrixInverse(V));
        SDVariable vT = sameDiff.transpose(V);

        SDVariable g = vT.mmul(vGrad);
        // Unit-norm columns of V (||v_j||_2 = 1) constrain dC_{j,j} = -sum_{k!=j} (V^T V)_{j,k} dC_{k,j},
        // contributing -(V^T V) @ diag(diag(g)) off-diagonal whenever V is non-orthogonal.
        SDVariable diagG = new MatrixDiagPart(sameDiff, g, false).outputs().get(0);
        SDVariable gNorm = g.sub(vT.mmul(V).mmul(new MatrixDiag(sameDiff, diagG, false).outputs().get(0)));
        SDVariable diagLambdaBar = new MatrixDiag(sameDiff, lambdaGrad, false).outputs().get(0);
        SDVariable mBar = diagLambdaBar.add(F.mul(gNorm));
        SDVariable aBar = vInvT.mmul(mBar).mmul(vT);
        return Arrays.asList(aBar);
    }

    @Override
    public String opName() {
        return "eig";
    }




}
