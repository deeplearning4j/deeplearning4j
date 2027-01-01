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

package org.nd4j.linalg.api.ops.impl.reduce.bp;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Arrays;
import java.util.List;


public class SquaredNormBp extends BaseReductionBp {

    public SquaredNormBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public SquaredNormBp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput1, origInput2, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public SquaredNormBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions){
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public SquaredNormBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public SquaredNormBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output1, output2, keepDims, dimensions);
        addArgs();

    }

    public SquaredNormBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public SquaredNormBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public SquaredNormBp(){}

    @Override
    public String opName() {
        return "reduce_sqnorm_bp";
    }

    /**
     * reduce_sqnorm_bp's output is z = 2*x*broadcast(gradAtOutput) (reduce_sqnorm.cpp:117-166): no
     * cross term between elements (unlike norm2/prod), so dL/dx = 2*u*broadcast(gradAtOutput) and
     * dL/d(gradAtOutput) = reduce_sum(2*u*x,dims,keepDims).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable gradAtOutput = arg(1);
        SDVariable u = grad.get(0);

        SDVariable keepDimsTrueTemplate = reduceSum(x, true);
        SDVariable gradOExpanded = expandGradOutput(gradAtOutput, keepDimsTrueTemplate);

        SDVariable dLdx = u.mul(gradOExpanded).mul(2.0);
        SDVariable dLdGradOutputKeepTrue = reduceSum(u.mul(x).mul(2.0), true);

        return wrapBpDiffResult(dLdx, collapseToGradOutputShape(dLdGradOutputKeepTrue, gradAtOutput));
    }
}
