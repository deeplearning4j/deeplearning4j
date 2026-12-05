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

package org.nd4j.linalg.api.ops.impl.scatter;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;


public class ScatterNd extends DynamicCustomOp {

    public ScatterNd(SameDiff sameDiff, SDVariable indices, SDVariable updates) {
        super(null, sameDiff, new SDVariable[]{indices, updates}, false);
    }

    /**
     * The native {@code scatter_nd} op is registered
     * {@code CUSTOM_OP_IMPL(scatter_nd, 3, 1, false, 0, 0)} -- it requires exactly 3
     * inputs (indices, updates, shape) to create a new tensor of the given shape,
     * distinct from the 2-input overload above. {@code lock}/{@code checkIndices}
     * map to the op's two B-args in order.
     */
    public ScatterNd(SameDiff sameDiff, SDVariable indices, SDVariable updates, SDVariable shape) {
        super(null, sameDiff, new SDVariable[]{indices, updates, shape}, false);
    }

    public ScatterNd(INDArray indices, INDArray updates, INDArray shape) {
        super(new INDArray[]{indices, updates, shape}, null);
    }

    public ScatterNd(){}

    @Override
    public String opName() {
        return "scatter_nd";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        return "ScatterNd";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradOut){
        //out = zeros plus the updates at their index rows, a repeated row adding each of them: an update's gradient is
        //dL/dOut at its row (a gatherNd). The indices, and the shape where one is given, get none.
        List<SDVariable> ret = new ArrayList<>(args().length);
        ret.add(sameDiff.zerosLike(arg(0)));
        ret.add(sameDiff.gatherNd(gradOut.get(0), arg(0)));
        for (int i = 2; i < args().length; i++) {
            ret.add(sameDiff.zerosLike(arg(i)));
        }
        return ret;
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){    //Indices, updates, shape
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 3, "Expected exactly 3 input datatypes for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(1));
    }

    @Override
    public boolean requiresZeroedOutput() {
        // ScatterNd writes to specific indices, leaving rest of output buffer unwritten
        return true;
    }
}
