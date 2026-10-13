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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.common.util.ArrayUtil;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class Svd extends DynamicCustomOp {
    public static final int DEFAULT_SWITCHNUM = 128;

    private boolean fullUV;
    private boolean computeUv;
    private int switchNum;

    public Svd(){ }

    public Svd(INDArray input, boolean full_matrices, INDArray s, INDArray u, INDArray v) {
        inputArguments.add(input);
        fullUV = full_matrices;
        computeUv = true;
        switchNum = DEFAULT_SWITCHNUM;


        outputArguments.add(s);
        outputArguments.add(u);
        outputArguments.add(v);

        addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUv), switchNum);
    }

    public Svd(SameDiff sd, SDVariable input, boolean fullUV, boolean computeUv) {
        this(sd, input, fullUV, computeUv, DEFAULT_SWITCHNUM);
    }

    public Svd(SameDiff sd, SDVariable input, boolean fullUV, boolean computeUv, int switchNum){
        super(sd, new SDVariable[]{input}, false);
        this.fullUV = fullUV;
        this.computeUv = computeUv;
        this.switchNum = switchNum;
        addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUv), switchNum);
    }

    public Svd(INDArray input, boolean fullUV, boolean computeUV, int switchNum) {
        addInputArgument(input);
        this.computeUv = computeUV;
        this.fullUV = fullUV;
        this.switchNum = switchNum;
        addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUV), switchNum);
    }

    @Override
    public String opName(){
        return "svd";
    }

    @Override
    public String tensorflowName() {
        return "Svd";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        this.fullUV = attributesForNode.get("full_matrices").getB();
        this.computeUv = attributesForNode.get("compute_uv").getB();
        this.switchNum = 16;
        addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUv), switchNum);
    }

    /**
     * The native op reads its flags as INT_ARG(0) fullUV, INT_ARG(1) calcUV, INT_ARG(2) switchNum and no B_ARG.
     * An op built from its arguments alone (the framework importers add the i-args to a default-constructed op)
     * must take the flags from there: computeUv decides how many outputs the op has.
     */
    @Override
    public void configureFromArguments() {
        if(iArguments.size() > 0)
            fullUV = iArguments.get(0) != 0;
        if(iArguments.size() > 1)
            computeUv = iArguments.get(1) != 0;
        if(iArguments.size() > 2)
            switchNum = iArguments.get(2).intValue();
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        super.setPropertiesForFunction(properties);
        boolean changed = false;
        Boolean full = getBooleanFromProperty("fullUV", properties);
        if(full != null) {
            fullUV = full;
            changed = true;
        }
        Boolean compute = getBooleanFromProperty(properties.containsKey("calcUV") ? "calcUV" : "computeUv", properties);
        if(compute != null) {
            computeUv = compute;
            changed = true;
        }
        Integer switchValue = getIntValueFromProperty("switchNum", properties);
        if(switchValue != null) {
            switchNum = switchValue;
            changed = true;
        }
        if(changed) {
            iArguments.clear();
            addIArgument(ArrayUtil.fromBoolean(fullUV), ArrayUtil.fromBoolean(computeUv), switchNum);
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        throw new UnsupportedOperationException("Not supported");
    }

    @Override
    public int getNumOutputs(){
        return computeUv ? 3 : 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        if(computeUv){
            DataType d = dataTypes.get(0);
            return Arrays.asList(d, d, d);
        } else {
            return Collections.singletonList(dataTypes.get(0));
        }
    }
}
