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


public class StandardDeviationBp extends BaseReductionBp {

    private boolean biasCorrected;

    public StandardDeviationBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean biasCorrected, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        this.biasCorrected = biasCorrected;
        addArgs();
    }

    public StandardDeviationBp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, boolean biasCorrected, long... dimensions) {
        super(sameDiff, origInput1, origInput2, gradAtOutput, keepDims, dimensions);
        this.biasCorrected = biasCorrected;
        addArgs();
    }

    public StandardDeviationBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean biasCorrected, boolean keepDims, long... dimensions){
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        this.biasCorrected = biasCorrected;
        addArgs();
    }

    public StandardDeviationBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, boolean biasCorrected, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output, keepDims, dimensions);
        this.biasCorrected = biasCorrected;
        addArgs();
    }

    public StandardDeviationBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, boolean biasCorrected, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output1, output2, keepDims, dimensions);
        this.biasCorrected = biasCorrected;
        addArgs();
    }

    public StandardDeviationBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions, boolean biasCorrected) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        this.biasCorrected = biasCorrected;
        addArgs();
    }

    public StandardDeviationBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions, boolean biasCorrected) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        this.biasCorrected = biasCorrected;
        addArgs();
    }


    public StandardDeviationBp(){}

    @Override
    protected void addArgs() {
        super.addArgs();
        addBArgument(biasCorrected);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        biasCorrected = bArguments.size() > 1 && bArguments.get(1);
    }

    @Override
    public String opName() {
        return "reduce_stdev_bp";
    }

    /**
     * reduce_stdev_bp's output is z = ((x-M)/(S*N'))*broadcast(gradAtOutput), M=mean(x,dims,keepDims=true),
     * S=std(x,dims,keepDims=true), N'=(biasCorrected?groupSize-1:groupSize) (reduceStDev.cpp:160-203).
     * Equivalent to reduce_variance_bp with its own incoming gradient pre-scaled by 1/(2S) (chain rule
     * through std=sqrt(variance)); substituting that into reduce_variance_bp's own second-order formula
     * (VarianceBp, this file's sibling) and simplifying (ds/dx_m=(x_m-M)/(S*N')) gives:
     *   dL/dx = G*(u - mean(u,dims,keepDims) - Cvec*E/N'), G=broadcast(gradAtOutput)/(S*N'),
     *           Cvec=(x-M)/S, E=reduce_sum(u*Cvec,dims,keepDims)
     *   dL/d(gradAtOutput) = E/N'
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable gradAtOutput = arg(1);
        SDVariable u = grad.get(0);

        SDVariable mean = reduceMean(x, true);
        SDVariable groupSize = reduceSum(sameDiff.onesLike(x), true);
        SDVariable nPrime = biasCorrected ? groupSize.sub(1.0) : groupSize;
        SDVariable centered = x.sub(mean);
        SDVariable std = sameDiff.math().sqrt(reduceSum(centered.mul(centered), true).div(nPrime));
        SDVariable gradOExpanded = expandGradOutput(gradAtOutput, mean);

        SDVariable cVec = centered.div(std);
        SDVariable g = gradOExpanded.div(std.mul(nPrime));
        SDVariable uBar = reduceMean(u, true);
        SDVariable e = reduceSum(u.mul(cVec), true);

        SDVariable dLdx = g.mul(u.sub(uBar).sub(cVec.mul(e).div(nPrime)));
        SDVariable dLdGradOutputKeepTrue = e.div(nPrime);

        return wrapBpDiffResult(dLdx, collapseToGradOutputShape(dLdGradOutputKeepTrue, gradAtOutput));
    }
}
