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

package org.nd4j.linalg.api.ops.impl.transforms.floating;

import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformFloatOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.Eig;

import java.util.Collections;
import java.util.List;

public class SqrtM extends DynamicCustomOp {

    public SqrtM(SameDiff sameDiff, SDVariable arg) {
        super(sameDiff, arg);
    }

    public SqrtM(SameDiff sameDiff, SDVariable[] args) {
        super(null, sameDiff, args);
    }

    public SqrtM() {
    }

    public SqrtM(INDArray[] inputs, INDArray[] outputs, List<Double> tArguments, long[] iArguments) {
        super(null, inputs, outputs, tArguments, iArguments);
    }

    public SqrtM( INDArray[] inputs, INDArray[] outputs, List<Double> tArguments, List<Long> iArguments) {
        super(null, inputs, outputs, tArguments, iArguments);
    }

    public SqrtM( INDArray[] inputs, INDArray[] outputs) {
        super(null, inputs, outputs);
    }

    public SqrtM(INDArray input) {
        this(new INDArray[]{input},null);
    }


    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // Y = sqrtm(A) commutes with A (both are functions of the same eigenvectors): for SPD A with
        // A = V diag(lambda) V^-1, Y = V diag(sqrt(lambda)) V^-1 on the SAME V. Writing M_A := V^-1 dA V
        // and M_Y := V^-1 dY V, the per-entry relation M_A[i,j] = M_Y[i,j] * (sqrt(lambda_i)+sqrt(lambda_j))
        // holds for BOTH the diagonal (i=j: dlambda_i = 2*sqrt(lambda_i)*d(sqrt(lambda_i))) and
        // off-diagonal (i!=j: dlambda_j-dlambda_i factors via difference-of-squares) cases alike, i.e. a
        // Hadamard product with the symmetric outer-sum matrix H_ij = sqrt(lambda_i)+sqrt(lambda_j). A
        // Hadamard/diagonal linear map is self-adjoint, so the reverse-mode relation uses the same H:
        // M_Abar = M_Ybar / H, M_Ybar := V^T @ Ybar @ V^-T, Abar := V^-T @ M_Abar @ V^T. The
        // eigendecomposition is recomputed here (via the existing Eig op) since sqrtm does not expose
        // its own V/lambda; this is valid for any SPD input, which is sqrtm's own domain of validity.
        SDVariable A = arg();
        SDVariable yBar = f1.get(0);

        List<SDVariable> eigOut = new Eig(sameDiff, A).outputs();
        SDVariable lambda = eigOut.get(0).get(SDIndex.all(), SDIndex.point(0));
        SDVariable V = eigOut.get(1).get(SDIndex.all(), SDIndex.all(), SDIndex.point(0));

        SDVariable vInv = sameDiff.math().matrixInverse(V);
        SDVariable vInvT = sameDiff.transpose(vInv);
        SDVariable vT = sameDiff.transpose(V);

        SDVariable s = sameDiff.math().sqrt(lambda);
        SDVariable sRow = s.reshape(1, -1);
        SDVariable sCol = s.reshape(-1, 1);
        SDVariable h = sRow.add(sCol);

        SDVariable mYBar = vT.mmul(yBar).mmul(vInvT);
        SDVariable mABar = mYBar.div(h);
        SDVariable aBar = vInvT.mmul(mABar).mmul(vT);
        return Collections.singletonList(aBar);
    }

    @Override
    public String opName() {
        return "sqrtm";
    }




}
