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

package org.nd4j.linalg.api.ops.impl.controlflow;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 *
 */
@NoArgsConstructor
public class Where extends DynamicCustomOp {
    public Where(SameDiff sameDiff, SDVariable[] args) {
        super(null, sameDiff, args);
    }

    public Where(String opName, INDArray[] inputs, INDArray[] outputs, List<Double> tArguments, List<Long> iArguments) {
        super(opName, inputs, outputs, tArguments, iArguments);
    }

    public Where(INDArray[] inputs, INDArray[] outputs) {
        super(null, inputs, outputs);
    }

    public Where(SameDiff sameDiff, SDVariable[] args, boolean inPlace) {
        super(null, sameDiff, args, inPlace);
    }

    public Where(SameDiff sd, SDVariable x, SDVariable y, SDVariable condition) {
        this(sd,new SDVariable[]{condition,x,y});
    }

    public Where(SameDiff sd, SDVariable condition) {
        this(sd,new SDVariable[]{condition});
    }

    public Where(SameDiff sd, SDVariable x, SDVariable condition) {
        this(sd,new SDVariable[]{condition,x});
    }

    public Where(INDArray x, INDArray y, INDArray condition) {
        this(new INDArray[]{condition,x,y},null);
    }

    public Where(INDArray x, INDArray condition) {
        this(new INDArray[]{condition,x},null);
    }

    public Where(INDArray condition) {
        this(new INDArray[]{condition},null);
    }

    @Override
    public String opName() {
        return "Where";
    }

    @Override
    public String tensorflowName() {
        return "Where";
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        // Where's output shape depends on the actual VALUES of the condition tensor
        // (how many elements are true). This changes every inference step, so we must
        // never cache the shape — always recompute from native.
        if (oc == null)
            return Nd4j.getExecutioner().calculateOutputShape(this);
        else
            return Nd4j.getExecutioner().calculateOutputShape(this, oc);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
        Preconditions.checkState(inputTypes != null && (inputTypes.size() == 1 || inputTypes.size() == 3),
                "Expected 1 or 3 input types, got %s for op %s",inputTypes, getClass());
        if(inputTypes.size() == 3) {
            Preconditions.checkState(inputTypes.get(1) == inputTypes.get(2), "X and Y input must be same type, got inputs %s for op %s", inputTypes, getClass());
            //Output type same as x/y types
            return Collections.singletonList(inputTypes.get(1));
        } else {
            //Coordinates of true elements
            //TODO allow this to be configured
            return Collections.singletonList(DataType.LONG);
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        if (args().length == 1) {
            return Collections.singletonList(sameDiff.zerosLike(arg(0)));
        }
        Preconditions.checkState(args().length == 3,
                "Where.doDiff expects 1 or 3 inputs, got %s", args().length);
        SDVariable cond = arg(0);
        SDVariable x = arg(1);
        SDVariable y = arg(2);
        SDVariable grad = i_v.get(0);
        SDVariable zeros = sameDiff.zerosLike(grad);
        SDVariable gradXFull = sameDiff.where(grad, zeros, cond);
        SDVariable gradYFull = sameDiff.where(zeros, grad, cond);
        SDVariable xShape = x.dataType() == grad.dataType() ? x : x.castTo(grad.dataType());
        SDVariable yShape = y.dataType() == grad.dataType() ? y : y.castTo(grad.dataType());
        SDVariable gradX = new AddBpOp(sameDiff, xShape, gradXFull, gradXFull).outputVariables()[0];
        SDVariable gradY = new AddBpOp(sameDiff, yShape, gradYFull, gradYFull).outputVariables()[0];
        return Arrays.asList(sameDiff.zerosLike(cond), gradX, gradY);
    }

    @Override
    public boolean requiresZeroedOutput() {
        // Where outputs only the indices of true elements, leaving rest of buffer unwritten
        return true;
    }
}
