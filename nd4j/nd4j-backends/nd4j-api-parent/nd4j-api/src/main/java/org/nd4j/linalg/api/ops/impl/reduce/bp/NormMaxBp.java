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


public class NormMaxBp extends BaseReductionBp {

    public NormMaxBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public NormMaxBp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput1, origInput2, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public NormMaxBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions){
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public NormMaxBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public NormMaxBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output1, output2, keepDims, dimensions);
    }

    public NormMaxBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public NormMaxBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public NormMaxBp(){}

    @Override
    public String opName() {
        return "reduce_norm_max_bp";
    }

    /**
     * reduce_norm_max_bp scatters sign(x)*gradAtOutput onto the argmax-of-|x| position per group, zero
     * elsewhere (reduce_norm_max.cpp:131-164): z = sign(x)*mask(x)*broadcast(gradAtOutput),
     * mask=indicator(|x|==max(|x|)). Both sign and mask are step functions treated as locally constant
     * a.e. (the same convention used for relu/max/min's own kinks elsewhere in this codebase), so
     * dL/dx=0 and dL/d(gradAtOutput)=reduce_sum(u*sign(x)*mask,dims,keepDims).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable gradAtOutput = arg(1);
        SDVariable u = grad.get(0);

        SDVariable absX = sameDiff.math().abs(x);
        SDVariable maxAbs = reduceMax(absX, true);
        SDVariable mask = absX.eq(maxAbs).castTo(x.dataType());
        SDVariable coeff = mask.mul(sameDiff.math().sign(x));
        SDVariable dLdGradOutputKeepTrue = reduceSum(u.mul(coeff), true);

        return wrapBpDiffResult(sameDiff.zerosLike(x), collapseToGradOutputShape(dLdGradOutputKeepTrue, gradAtOutput));
    }
}
