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


public class MinBp extends BaseReductionBp {

    public MinBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public MinBp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput1, origInput2, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public MinBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions){
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public MinBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public MinBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output1, output2, keepDims, dimensions);
        addArgs();

    }

    public MinBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public MinBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public MinBp(){}

    @Override
    public String opName() {
        return "reduce_min_bp";
    }

    /**
     * reduce_min_bp scatters gradAtOutput onto the argmin position per group, zero elsewhere
     * (reduce_min.cpp:131-149): z = mask(x)*broadcast(gradAtOutput), mask=indicator(x==min(x)).
     * Away from ties (a step function, matching the relu-family a.e. convention used throughout this
     * codebase's other mask-based bps), dL/dx=0 and dL/d(gradAtOutput)=reduce_sum(u*mask,dims,keepDims).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable gradAtOutput = arg(1);
        SDVariable u = grad.get(0);

        SDVariable minVal = reduceMin(x, true);
        SDVariable mask = x.eq(minVal).castTo(x.dataType());
        SDVariable dLdGradOutputKeepTrue = reduceSum(u.mul(mask), true);

        return wrapBpDiffResult(sameDiff.zerosLike(x), collapseToGradOutputShape(dLdGradOutputKeepTrue, gradAtOutput));
    }
}
