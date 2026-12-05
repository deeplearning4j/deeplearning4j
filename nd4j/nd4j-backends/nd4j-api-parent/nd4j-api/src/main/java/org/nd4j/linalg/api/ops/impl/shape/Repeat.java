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
import lombok.val;
import onnx.Onnx;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.descriptors.properties.PropertyMapping;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class Repeat extends DynamicCustomOp {
    private int jaxis;

    public Repeat(int axis) {
        this.jaxis = axis;
    }

    public Repeat(SameDiff sameDiff, SDVariable[] args, int axis) {
        super(null, sameDiff, args);
        this.jaxis = axis;
        if (args.length == 2) addIArgument(axis);
    }

    public Repeat(INDArray[] inputs, INDArray[] outputs, List<Double> tArguments, List<Long> iArguments, int axis) {
        super(null, inputs, outputs, tArguments, iArguments);
        this.jaxis = axis;
    }

    public Repeat(INDArray[] inputs, INDArray[] outputs, int axis) {
        super(null, inputs, outputs);
        this.jaxis = axis;
        if (inputs.length == 2) addIArgument(axis);
    }

    public Repeat(SameDiff sameDiff, SDVariable[] args, boolean inPlace, int axis) {
        super(null, sameDiff, args, inPlace);
        this.jaxis = axis;
        if (args.length == 2) addIArgument(axis);
    }

    /**
     * Counts remain a runtime graph input; only the axis is an integer argument.
     */
    public Repeat(SameDiff sd, SDVariable input, SDVariable repeats, int axis) {
        this(sd, new SDVariable[]{input, repeats}, axis);
    }

    public Repeat(INDArray input, INDArray repeats, int axis) {
        this(new INDArray[]{input, repeats}, null, axis);
    }


    @Override
    public Map<String, Object> propertiesForFunction() {
        int axis = iArguments.isEmpty() ? jaxis : iArguments.get(iArguments.size() - 1).intValue();
        return Collections.<String,Object>singletonMap("jaxis", axis);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (!iArguments.isEmpty()) jaxis = iArguments.get(iArguments.size() - 1).intValue();
    }


    @Override
    public String opName() {
        return "repeat";
    }


    @Override
    public Map<String, Map<String, PropertyMapping>> mappingsForFunction() {
        Map<String, Map<String, PropertyMapping>> ret = new HashMap<>();
        Map<String, PropertyMapping> map = new HashMap<>();

        val axisMapping = PropertyMapping.builder()
                .onnxAttrName("axis")
                .tfInputPosition(-1)
                .propertyNames(new String[]{"jaxis"})
                .build();

        map.put("jaxis", axisMapping);

        ret.put(tensorflowName(), map);
        ret.put(onnxName(), map);

        return ret;
    }


    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {
        super.initFromOnnx(node, initWith, attributesForNode, graph);
    }

    @Override
    public String onnxName() {
        return "Repeat";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        int axis = iArguments.isEmpty() ? jaxis : iArguments.get(iArguments.size() - 1).intValue();
        SDVariable counts;
        if (args().length == 2) {
            counts = arg(1);
        } else {
            long[] values = new long[iArguments.size() - 1];
            for (int i = 0; i < values.length; i++) values[i] = iArguments.get(i);
            counts = sameDiff.constant(Nd4j.createFromArray(values));
        }
        SDVariable shape = sameDiff.shape(arg(0));
        SDVariable rank = sameDiff.rank(arg(0)).castTo(DataType.LONG);
        SDVariable axisValue = axis < 0 ? rank.add(axis) : sameDiff.constant((long) axis);
        SDVariable zero = sameDiff.constant(0L);
        SDVariable one = sameDiff.constant(1L);
        SDVariable axisSize = sameDiff.gather(shape, axisValue, 0);
        SDVariable before = sameDiff.range(zero, axisValue, one, DataType.LONG);
        SDVariable after = sameDiff.range(axisValue.add(1), rank, one, DataType.LONG);
        SDVariable outer = sameDiff.math().prod(sameDiff.gather(shape, before, 0));
        SDVariable inner = sameDiff.math().prod(sameDiff.gather(shape, after, 0));
        SDVariable outputAxis = sameDiff.gather(sameDiff.shape(i_v.get(0)), axisValue, 0);
        SDVariable ids = new Repeat(sameDiff,
                sameDiff.range(zero, axisSize, one, DataType.LONG), counts, 0).outputVariable();
        SDVariable updates = i_v.get(0).reshape(sameDiff.stack(0, outer, outputAxis, inner)).permute(1, 0, 2);
        // Duplicate index rows add their updates: this is a segment sum, including empty segments.
        SDVariable summed = sameDiff.scatterNd(ids.reshape(-1, 1), updates,
                sameDiff.stack(0, axisSize, outer, inner));
        SDVariable ret = summed.permute(1, 0, 2).reshape(shape);
        return args().length == 2 ? Arrays.asList(ret, sameDiff.zerosLike(counts)) : Collections.singletonList(ret);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && (dataTypes.size() == 1 || dataTypes.size() == 2),
                "Repeat expects data and optional integer counts");
        if (dataTypes.size() == 2) Preconditions.checkState(dataTypes.get(1).isIntType(), "Repeat counts must be integer");
        //Output type is always same as input type
        return Collections.singletonList(dataTypes.get(0));
    }

}
