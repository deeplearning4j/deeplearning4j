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

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

@Slf4j
public class Unique extends DynamicCustomOp {
    public static final DataType DEFAULT_IDX_DTYPE = DataType.INT;

    private DataType idxDataType;

    public Unique(){ }

    public Unique(SameDiff sd, SDVariable in){
        super(sd, new SDVariable[]{in}, false);
    }

    @Override
    public String opName(){
        return "unique";
    }

    @Override
    public String[] tensorflowNames() {
        return new String[]{"Unique","UniqueV2"};
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        List<SDVariable> gradients = new ArrayList<>();
        if (arg(0).dataType().isFPType()) {
            SDVariable membership = arg(0).reshape(-1, 1).eq(outputVariables()[0].reshape(1, -1))
                    .castTo(arg(0).dataType());
            // Distinct values are projections; at duplicates, distribute the subgradient equally.
            SDVariable counts = membership.sum(true, 0).reshape(-1, 1);
            SDVariable dx = membership.mmul(i_v.get(0).reshape(-1, 1).div(counts));
            gradients.add(sameDiff.reshape(dx, sameDiff.shape(arg(0))));
        } else {
            gradients.add(sameDiff.zerosLike(arg(0)));
        }
        for (int i = 1; i < args().length; i++) {
            gradients.add(sameDiff.zerosLike(arg(i)));
        }
        return gradients;
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && dataTypes.size() >= 1, "Expected exactly 1 or more input datatypes for %s, got %s", getClass(), dataTypes);
        if(dataTypes.size() > 1)
            log.warn("Using returning first data type of type " + dataTypes.get(0) + " for input");
        return Arrays.asList(dataTypes.get(0), (idxDataType == null ? DEFAULT_IDX_DTYPE : idxDataType));
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        // Unique output shape depends on how many distinct values are in the input.
        // This changes every inference step, so never cache — always recompute from native.
        if (oc == null)
            return Nd4j.getExecutioner().calculateOutputShape(this);
        else
            return Nd4j.getExecutioner().calculateOutputShape(this, oc);
    }

    @Override
    public boolean outputShapeDependsOnInputData(OpContext oc) {
        // unique's output shape depends on the distinct-value COUNT discovered during
        // execution (OP_TRAIT_DYNAMIC_OUTPUT_SIZE), not on reading a dedicated shape-control
        // input's value during shape inference (OP_TRAIT_VALUE_DEPENDENT_SHAPE). unique never
        // calls setShapeValueInputs(), so the DynamicCustomOp base implementation would answer
        // this via native's "no shape-value inputs declared" fallback, which is only
        // coincidentally true today (it degenerates to numInputs() > 0) and isn't tied to the
        // actual reason unique's shape varies. Ask for the real trait directly instead.
        //
        // Deliberately OP_TRAIT_DYNAMIC_OUTPUT_SIZE, not the broader OP_TRAIT_DATA_DEPENDENT:
        // unique.cpp's addTraits() carries both bits, but DYNAMIC_OUTPUT_SIZE is the one that
        // actually means "output size depends on runtime data" -- DATA_DEPENDENT alone (e.g.
        // reshape, range, create_view) does not imply this and must not bypass the shape cache.
        return OpTraits.has(opName(), OpTraits.DYNAMIC_OUTPUT_SIZE);
    }

    @Override
    public boolean requiresZeroedOutput() {
        // Unique outputs vary in size based on input data values
        return true;
    }
}
