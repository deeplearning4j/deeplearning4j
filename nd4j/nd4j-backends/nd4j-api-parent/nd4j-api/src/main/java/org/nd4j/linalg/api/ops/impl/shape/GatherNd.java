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

package org.nd4j.linalg.api.ops.impl.shape;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * GatherND op
 */
@NoArgsConstructor
public class GatherNd extends DynamicCustomOp {

    public GatherNd(SameDiff sameDiff, SDVariable input, SDVariable indices) {
        super(null, sameDiff, new SDVariable[] {input, indices});
    }

    public GatherNd(INDArray df, INDArray indices) {
        super(new INDArray[]{df, indices}, null);
    }

    public GatherNd(INDArray[] inputs, INDArray[] outputs){
        super(inputs, outputs);
    }

    @Override
    public String opName() {
        return "gather_nd";
    }

    @Override
    public String onnxName() {
        return "GatherND";
    }


    @Override
    public String[] tensorflowNames() {
        return new String[]{"GatherNd"};
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        //Output type is same as (first) input type
        return Collections.singletonList(dataTypes.get(0));
    }

    /**
     * Gradient of gather_nd w.r.t. params: scatter_nd_add(zeros_like(params), indices, gradOut).
     * Each output row came from exactly one params slice (indices[...]), so the VJP routes gradOut
     * back to that slice; duplicate index rows accumulate via scatter_nd_add's own semantics
     * (mirrors how ScatterNdAdd.doDiff routes its updates-gradient back through gatherNd). There is
     * no gradient w.r.t. the integer indices.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable gradAtOut = i_v.get(0);
        SDVariable paramsArg = arg(0);
        SDVariable indicesArg = arg(1);
        SDVariable dParams = sameDiff.scatterNdAdd(sameDiff.zerosLike(paramsArg), indicesArg, gradAtOut);
        return Arrays.asList(dParams, sameDiff.zerosLike(indicesArg));
    }
}
