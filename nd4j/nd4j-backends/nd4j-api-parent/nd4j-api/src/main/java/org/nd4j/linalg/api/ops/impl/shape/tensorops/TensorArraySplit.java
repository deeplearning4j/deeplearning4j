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

package org.nd4j.linalg.api.ops.impl.shape.tensorops;

import onnx.Onnx;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class TensorArraySplit extends BaseTensorOp {
    public TensorArraySplit(String name, SameDiff sameDiff, SDVariable[] args){
        super(name, sameDiff, args);
    }
    public TensorArraySplit(SameDiff sameDiff, SDVariable[] args){
        super(null, sameDiff, args);
    }

    public TensorArraySplit(){}

    @Override
    public String[] tensorflowNames() {
        return new String[]{"TensorArraySplit", "TensorArraySplitV2", "TensorArraySplitV3"};
    }

    @Override
    public String toString() {
        return opName();
    }

    @Override
    public String opName() {
        return "split_list";
    }


    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataType) {
        //Dummy float variable
        return Collections.singletonList(DataType.FLOAT);
    }

    /**
     * split_list's gradient: the exact inverse of TensorArrayConcat (see that class's
     * doDiff for the full {@code split <-> concat} rationale). f1.get(0) is whatever this op's
     * own output variable's gradient was registered as - by construction (see
     * TensorArrayConcat#doDiff) that is exactly the shared gradient list, already
     * populated by concatenating the downstream gradient at these same per-element
     * sizes. Concatenating that list back together reconstructs grad_values with
     * exactly "values"'s original shape. The list argument's own gradient is a
     * pass-through; sizes is non-differentiable (zerosLike).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable gradFlowIn = f1.get(0);
        SDVariable sizesVar = arg(2);
        SDVariable gradValues = new TensorArrayConcat(sameDiff, new SDVariable[]{gradFlowIn}).outputVariable();
        List<SDVariable> grads = new ArrayList<>(3);
        grads.add(gradFlowIn);
        grads.add(gradValues);
        grads.add(sameDiff.zerosLike(sizesVar));
        return grads;
    }
}
