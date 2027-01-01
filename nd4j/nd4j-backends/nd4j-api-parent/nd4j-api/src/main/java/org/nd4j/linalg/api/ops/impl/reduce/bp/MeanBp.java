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


public class MeanBp extends BaseReductionBp {
    public MeanBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();
    }

    public MeanBp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, long... dimensions) {
        super(sameDiff, origInput1, origInput2, gradAtOutput, keepDims, dimensions);
        addArgs();
    }

    public MeanBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions){
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();
    }

    public MeanBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output, keepDims, dimensions);
        addArgs();
    }

    public MeanBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output1, output2, keepDims, dimensions);
        addArgs();
    }

    public MeanBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        addArgs();
    }

    public MeanBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        addArgs();
    }

    public MeanBp(){}

    @Override
    public String opName() {
        return "reduce_mean_bp";
    }

    /**
     * reduce_mean_bp's output is {@code broadcast(gradAtOutput) * (gradO.length/input.length)}
     * (reduceMean.cpp:140-162): constant in x (dL/dx = 0), linear in gradAtOutput via the
     * broadcast-and-scale-by-1/N operator, whose adjoint is exactly the forward reduce_mean op
     * (same keepDims/dimensions) applied to u.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable u = grad.get(0);
        SDVariable dLdGradOutput = reduceMean(u, keepDims);
        return wrapBpDiffResult(sameDiff.zerosLike(x), dLdGradOutput);
    }
}
