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
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Arrays;
import java.util.List;


public class CumProdBp extends BaseReductionBp {

    private boolean exclusive;
    private boolean reverse;

    public CumProdBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean exclusive, boolean reverse, long... axis) {
        super(sameDiff, origInput, gradAtOutput, false, axis);
        this.exclusive = exclusive;
        this.reverse = reverse;

        iArguments.clear();
        tArguments.clear();
        addArgs();
    }

    public CumProdBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean exclusive, boolean reverse, long... axis){
        super(origInput, gradAtOutput, output, false, axis);
        this.exclusive = exclusive;
        this.reverse = reverse;

        iArguments.clear();
        tArguments.clear();
        addArgs();
    }


    public CumProdBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();

    }

    public CumProdBp(SameDiff sameDiff, SDVariable origInput1, SDVariable origInput2, SDVariable gradAtOutput, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(sameDiff, origInput1, origInput2, gradAtOutput, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(INDArray origInput1, INDArray origInput2, INDArray gradAtOutput, INDArray output1, INDArray output2, boolean keepDims, boolean exclusive, boolean reverse, long... dimensions) {
        super(origInput1, origInput2, gradAtOutput, output1, output2, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(INDArray origInput, INDArray gradAtOutput, INDArray output, boolean keepDims, INDArray dimensions, boolean exclusive, boolean reverse) {
        super(origInput, gradAtOutput, output, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(SameDiff sameDiff, SDVariable origInput, SDVariable gradAtOutput, boolean keepDims, SDVariable dimensions, boolean exclusive, boolean reverse) {
        super(sameDiff, origInput, gradAtOutput, keepDims, dimensions);
        this.exclusive = exclusive;
        this.reverse = reverse;
        addArgs();
    }

    public CumProdBp(){}

    @Override
    public int getNumOutputs() {
        if (args().length == 2)
            return 1;
        else
            return 2;
    }


    @Override
    protected void addArgs(){
        addIArgument(exclusive ? 1 : 0);
        addIArgument(reverse ? 1 : 0);
        if(dimensions != null && dimensions.length > 0){
            addIArgument(dimensions);
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        if (dataTypes != null && dataTypes.size() == 3) {
            // (input, axis, gradient): gradients for the input and for the (discrete) axis
            Preconditions.checkState(dataTypes.get(0).isFPType(), "First input must be a floating point type, got %s", dataTypes.get(0));
            return Arrays.asList(dataTypes.get(0), dataTypes.get(1));
        }
        return super.calculateOutputDataTypes(dataTypes);
    }

    @Override
    public String opName() {
        return "cumprod_bp";
    }
}
