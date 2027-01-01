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


public class Norm2Bp extends BaseReductionBp {

    public Norm2Bp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public Norm2Bp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput1, origInput2, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public Norm2Bp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions){
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public Norm2Bp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public Norm2Bp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output1, output2, keepDims, dimensions);
        addArgs();

    }

    public Norm2Bp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public Norm2Bp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public Norm2Bp(){}

    @Override
    public String opName() {
        return "reduce_norm2_bp";
    }

    /**
     * reduce_norm2_bp's output is z=(x/a)*broadcast(gradAtOutput), a=norm2(x,dims,keepDims=true)
     * (reduce_norm2.cpp:108-157). Deriving d(z_i)/dx_m = (delta_im/a - x_i*x_m/a^3)*gradO and summing
     * against upstream u over the group gives dL/dx=(gO/a)*u-(gO*D/a^3)*x, D=reduce_sum(u*x,dims,keepDims);
     * dL/d(gradAtOutput)=D/a (collapsed to gradAtOutput's real shape).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable gradAtOutput = arg(1);
        SDVariable u = grad.get(0);

        SDVariable a = reduceNorm2(x, true);
        SDVariable gradOExpanded = expandGradOutput(gradAtOutput, a);
        SDVariable d = reduceSum(u.mul(x), true);

        SDVariable dLdx = gradOExpanded.div(a).mul(u)
                .sub(gradOExpanded.mul(d).div(a.mul(a).mul(a)).mul(x));
        SDVariable dLdGradOutputKeepTrue = d.div(a);

        return wrapBpDiffResult(dLdx, collapseToGradOutputShape(dLdGradOutputKeepTrue, gradAtOutput));
    }
}
