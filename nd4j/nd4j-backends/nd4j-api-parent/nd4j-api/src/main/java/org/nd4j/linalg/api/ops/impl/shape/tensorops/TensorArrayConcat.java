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
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.Op;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class TensorArrayConcat extends BaseTensorOp {

    public TensorArrayConcat(String name, SameDiff sameDiff, SDVariable[] args){
        super(name, sameDiff, args);
    }
    public TensorArrayConcat(SameDiff sameDiff, SDVariable[] args){
        super(null, sameDiff, args);
    }

    public TensorArrayConcat(){}

    public TensorArrayConcat(SameDiff sd, SDVariable inputVar) {
        this(sd,new SDVariable[]{inputVar});
    }

    public TensorArrayConcat(INDArray inputVar) {

    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op name found for " + opName());
    }

    @Override
    public String[] tensorflowNames() {
        return new String[]{"TensorArrayConcat", "TensorArrayConcatV2", "TensorArrayConcatV3"};
    }


    @Override
    public String toString() {
        return opName();
    }

    @Override
    public String opName() {
        return "stack_list";
    }

    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {
        throw new UnsupportedOperationException();
    }

    @Override
    public Op.Type opType() {
        return Op.Type.CUSTOM;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataType) {
        //Same output type as the TensorArray - which is defined by input 0. Resolved via
        //resolveListElementDataType (not a direct cast to TensorArray) because input 0 may
        //be a chained TensorArraySplit/TensorArrayScatter output rather than a bare
        //TensorArray - a direct cast crashes with ClassCastException for those (exactly
        //the shape the split <-> concat gradient pairing below produces).
        SDVariable tArr = arg(0);
        DataType dt = BaseTensorOp.resolveListElementDataType(sameDiff, tArr);
        return Collections.singletonList(dt != null ? dt : DataType.FLOAT);
    }

    /**
     * stack_list/concat's gradient: {@code concat <-> split} is the size-preserving inverse pair
     * documented for this op family. The incoming gradient for the concatenated output
     * is split back into the shared gradient list (see {@link BaseTensorOp#gradTensorArray})
     * using TensorArraySplit's list-auto-sizing path - passing the FORWARD list itself
     * (not a separately tracked sizes vector) as TensorArraySplit's third argument tells
     * its execution handler (see InferenceSession#getOutputsHelperTensorArrayOps) to
     * derive each piece's size directly from that list's actual runtime elements. This
     * works regardless of how many elements the list holds or which op
     * (TensorArrayWrite/TensorArrayScatter/TensorArraySplit/UnstackList) populated it -
     * no graph-construction-time knowledge of the list's length, and no per-producer
     * special-casing, is required.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable gradOut = f1.get(0);
        SDVariable listVar = arg(0);
        BaseTensorOp root = BaseTensorOp.resolveListRoot(sameDiff, listVar);
        Preconditions.checkState(root != null, "TensorArrayConcat gradient: could not resolve list root for %s", listVar.name());
        SDVariable gradFlowIn = root.gradFlow(gradOut.dataType());
        SDVariable gradTaOut = new TensorArraySplit(sameDiff,
                new SDVariable[]{gradFlowIn, gradOut, listVar}).outputVariable();
        root.setGradFlow(gradTaOut);
        return Collections.singletonList(gradTaOut);
    }
}
