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

package org.nd4j.linalg.api.ops.random.impl;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Collections;
import java.util.List;
import java.util.Map;

public class Range extends DynamicCustomOp {
    private Double from;
    private Double to;
    private Double delta;
    private DataType dataType;

    public Range() {
        // no-op
    }

    public Range(SameDiff sd, double from, double to, double step, DataType dataType){
        super(null, sd, new SDVariable[0]);
        addTArgument(from, to, step);
        addDArgument(dataType);
        this.from = from;
        this.to = to;
        this.delta = step;
        this.dataType = dataType;
    }

    /**
     * Integer-arg form: wires {@code from}/{@code to}/{@code step} as I-args rather than
     * T-args. range.cpp's {@code DECLARE_SHAPE_FN} takes the {@code numIArgs > 0} branch
     * ({@code INT_ARG(0,1,2)}) and, when a D-arg is also present, honors it verbatim as the
     * output dtype instead of inferring INT32/INT64 from the limit value -- matching the
     * {@code double} constructor above's T-arg + D-arg wiring, just over the integer path.
     */
    public Range(SameDiff sd, long from, long to, long step, DataType dataType){
        super(null, sd, new SDVariable[0]);
        addIArgument(from, to, step);
        addDArgument(dataType);
        this.from = (double) from;
        this.to = (double) to;
        this.delta = (double) step;
        this.dataType = dataType;
    }

    public Range(double from, double to, double step, DataType dataType){
        addTArgument(from, to, step);
        this.from = from;
        this.to = to;
        this.delta = step;
        this.dataType = dataType;
        addDArgument(dataType);
    }

    public Range(SameDiff sd, SDVariable from, SDVariable to, SDVariable step, DataType dataType){
        super(null, sd, new SDVariable[]{from, to, step});
        this.dataType = dataType;
        addDArgument(dataType);
    }

    public Range(INDArray from, INDArray to, INDArray step, DataType dataType){
        super(new INDArray[]{from, to, step}, null);
        this.dataType = dataType;
        addDArgument(dataType);
    }


    @Override
    public int opNum() {
        return 4;
    }

    @Override
    public String opName() {
        return "range";
    }

    @Override
    public String onnxName() {
        return "Range";
    }

    @Override
    public String tensorflowName() {
        return "Range";
    }


    @Override
    public void configureFromArguments() {
        if(!iArguments.isEmpty()) {
            this.from = iArguments.get(0).doubleValue();
            this.to = iArguments.get(1).doubleValue();
            this.delta = iArguments.get(2).doubleValue();
        }

        if(!tArguments.isEmpty()) {
            this.from = tArguments.get(0).doubleValue();
            this.to = tArguments.get(1).doubleValue();
            this.delta = tArguments.get(2).doubleValue();
        }

        // calculateOutputDataTypes needs dataType back after deserialization
        if(dArguments != null && !dArguments.isEmpty()) {
            this.dataType = dArguments.get(0);
        }
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        super.setPropertiesForFunction(properties);
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Collections.emptyList();
    }

    @Override
    public Op.Type opType() {
        return Op.Type.CUSTOM;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes == null || inputDataTypes.isEmpty() || inputDataTypes.size() == 3,
                "Expected no input datatypes (no args) or 3 input datatypes for %s, got %s", getClass(), inputDataTypes);
        if (dataType != null)
            return Collections.singletonList(dataType);
        // Without a data type argument, predict what the native shape function picks: the input type,
        // INT or LONG for integer arguments, or the default floating type for floating arguments.
        if (inputDataTypes != null && !inputDataTypes.isEmpty())
            return Collections.singletonList(inputDataTypes.get(0));
        if (!iArguments.isEmpty()) {
            long limit = iArguments.size() == 1 ? iArguments.get(0) : iArguments.get(1);
            return Collections.singletonList(limit > Integer.MAX_VALUE ? DataType.LONG : DataType.INT);
        }
        return Collections.singletonList(Nd4j.defaultFloatingPointType());
    }

}
