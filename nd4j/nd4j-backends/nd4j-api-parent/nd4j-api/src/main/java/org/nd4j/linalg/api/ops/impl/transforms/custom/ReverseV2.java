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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class ReverseV2 extends DynamicCustomOp {
    public ReverseV2() {
        super();
    }

    /**
     * Constructor for TF ReverseV2 with axis as second input
     * @param sameDiff SameDiff instance
     * @param input Input tensor to reverse
     * @param axis Axis tensor specifying which dimensions to reverse
     */
    public ReverseV2(SameDiff sameDiff, SDVariable input, SDVariable axis) {
        super(sameDiff, new SDVariable[]{input, axis});
    }

    @Override
    public String opName() {
        return "reverse_v2";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        return "ReverseV2";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {

    }

    @Override
    public void configureFromArguments() {
        // Tensor axes remain execution inputs, never a snapshot in integer arguments.
        if (args() != null && args().length >= 2) {
            iArguments.clear();
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // Reversal is self-adjoint, with the same runtime axis input in both directions.
        SDVariable[] a = args();
        List<SDVariable> grads = new ArrayList<>();
        if (a != null && a.length >= 2) {
            grads.add(new ReverseV2(sameDiff, f1.get(0), a[1]).outputVariable());
            grads.add(sameDiff.zerosLike(a[1]));
        } else {
            grads.add(new Reverse(sameDiff, f1.get(0), iArgs()).outputVariable());
        }
        return grads;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        //2nd input is dynamic axis
        Preconditions.checkState(dataTypes != null && (dataTypes.size() == 1 || dataTypes.size() == 2),
                "Expected 1 or 2 input datatypes for %s, got %s", getClass(), dataTypes);
        return Collections.singletonList(dataTypes.get(0));
    }

}
