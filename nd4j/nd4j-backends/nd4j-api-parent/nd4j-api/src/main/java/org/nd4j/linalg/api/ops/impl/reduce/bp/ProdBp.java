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


public class ProdBp extends BaseReductionBp {

    public ProdBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public ProdBp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput1, origInput2, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public ProdBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions){
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public ProdBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public ProdBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output1, output2, keepDims, dimensions);
        addArgs();

    }

    public ProdBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();

    }

    public ProdBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();

    }

    public ProdBp(){}

    @Override
    public String opName() {
        return "reduce_prod_bp";
    }

    /**
     * reduce_prod_bp's output is dLdx = gO*P(x), where P(x)[k] = product of every OTHER element
     * in x's reduction group (reduce_prod.cpp's reduce_prod_bp, computed there zero-safely as
     * exclusivePrefixProd*exclusiveSuffixProd). dL/d(gradAtOutput) is just the broadcast's
     * adjoint, reduce_sum(u*P(x)) - no division involved once P(x) itself is division-free.
     * The product rule differentiates P=prefix*suffix through the two exclusive scans:
     * dx=gO*(prefixBp(x,u*suffix)+suffixBp(x,u*prefix)). These polynomial adjoints remain
     * exact at any number of zeros and support further differentiation without zero masks.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable gradAtOutput = arg(1);
        SDVariable u = grad.get(0);

        SDVariable p = reduceProd(x, true);
        SDVariable gradOExpanded = expandGradOutput(gradAtOutput, p);

        SDVariable prefixExcl = cumulativeExclusiveProd(x, false);
        SDVariable suffixExcl = cumulativeExclusiveProd(x, true);
        SDVariable productOfOthers = prefixExcl.mul(suffixExcl);

        SDVariable throughPrefix = cumulativeExclusiveProdBp(x, u.mul(suffixExcl), false);
        SDVariable throughSuffix = cumulativeExclusiveProdBp(x, u.mul(prefixExcl), true);
        SDVariable dLdx = gradOExpanded.mul(throughPrefix.add(throughSuffix));
        SDVariable dLdGradOutputKeepTrue = reduceSum(u.mul(productOfOthers), true);

        return wrapBpDiffResult(dLdx, collapseToGradOutputShape(dLdGradOutputKeepTrue, gradAtOutput));
    }
}
