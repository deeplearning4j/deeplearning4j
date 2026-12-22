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
import org.nd4j.linalg.api.buffer.DataType;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class TensorArrayRead extends BaseTensorOp {

    protected DataType importDataType;

    public TensorArrayRead(String name, SameDiff sameDiff, SDVariable[] args){
        super(name, sameDiff, args);
        this.importDataType = args[0].dataType();
    }
    public TensorArrayRead(SameDiff sameDiff, SDVariable[] args){
        super(null, sameDiff, args);
        this.importDataType = args[0].dataType();


    }

    public TensorArrayRead(){}

    @Override
    public String[] tensorflowNames() {
        return new String[]{"TensorArrayRead", "TensorArrayReadV2", "TensorArrayReadV3"};
    }


    @Override
    public String opName() {
        return "read_list";
    }

    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {
    }

    /**
     * read_list's gradient: the incoming gradient for the value read out of the list
     * (f1.get(0)) is written back into the shared gradient list (see
     * {@link BaseTensorOp#gradTensorArray}) at the SAME index it was read from - the
     * {@code read <-> write} pairing documented for this op family. The list argument's own
     * gradient is that write's output (chained via gradFlow); the index argument is
     * non-differentiable (zerosLike, matching Gather#doDiff's indicesGrad convention).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable gradOut = f1.get(0);
        SDVariable listVar = arg(0);
        SDVariable idxVar = arg(1);
        BaseTensorOp root = BaseTensorOp.resolveListRoot(sameDiff, listVar);
        Preconditions.checkState(root != null, "TensorArrayRead gradient: could not resolve list root for %s", listVar.name());
        SDVariable gradFlowIn = root.gradFlow(gradOut.dataType());
        SDVariable gradTaOut = new TensorArrayWrite(sameDiff,
                new SDVariable[]{gradFlowIn, idxVar, gradOut}).outputVariable();
        root.setGradFlow(gradTaOut);
        List<SDVariable> grads = new ArrayList<>(2);
        grads.add(gradTaOut);
        grads.add(sameDiff.zerosLike(idxVar));
        return grads;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataType) {
        //Same output type as the list's elements. Resolved structurally first (the
        //declared TensorArray/UnstackList element dtype), falling back to importDataType
        //(args[0]'s own dtype, as recorded at construction time for TF-import
        //compatibility) only when that resolution fails - e.g. a genuinely external/
        //placeholder-rooted list. Resolving structurally first matters because arg(0) is
        //frequently a chained TensorArrayWrite/TensorArrayScatter/TensorArraySplit output
        //(the shape doDiff()'s gradFlow chaining produces) whose OWN dtype is just the
        //dummy marker value, not the list's real element dtype.
        SDVariable tArr = arg(0);
        DataType dt = BaseTensorOp.resolveListElementDataType(sameDiff, tArr);
        if (dt == null) {
            dt = importDataType;
        }
        return Collections.singletonList(dt);
    }
}
