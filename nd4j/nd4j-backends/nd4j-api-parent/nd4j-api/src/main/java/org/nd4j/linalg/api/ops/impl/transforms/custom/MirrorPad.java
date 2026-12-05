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
import lombok.val;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.descriptors.properties.AttributeAdapter;
import org.nd4j.imports.descriptors.properties.PropertyMapping;
import org.nd4j.imports.descriptors.properties.adapters.StringNotEqualsAdapter;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.*;

@Slf4j
public class MirrorPad extends DynamicCustomOp {
    protected boolean isSymmetric = false;

    public MirrorPad() {
        //
    }

    /** mirror_pad's mode IArg: 0 REFLECT, 1 SYMMETRIC (mirrorPad.cpp). */
    public MirrorPad(SameDiff sameDiff, SDVariable input, SDVariable paddings, boolean isSymmetric) {
        super(null, sameDiff, new SDVariable[]{input, paddings}, false);
        this.isSymmetric = isSymmetric;
        addIArgument(isSymmetric ? 1 : 0);
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    @Override
    public String opName() {
        return "mirror_pad";
    }

    @Override
    public String tensorflowName() {
        return "MirrorPad";
    }

    @Override
    public Map<String, Map<String, AttributeAdapter>> attributeAdaptersForFunction() {
        Map<String, Map<String, AttributeAdapter>> ret = new HashMap<>();
        Map<String, AttributeAdapter> tfMappings = new LinkedHashMap<>();

        // :)
        tfMappings.put("isSymmetric", new StringNotEqualsAdapter("REFLECT"));

        ret.put(tensorflowName(), tfMappings);

        return ret;
    }

    @Override
    public Map<String, Map<String, PropertyMapping>> mappingsForFunction() {
        Map<String, Map<String, PropertyMapping>> ret = new HashMap<>();
        Map<String, PropertyMapping> map = new HashMap<>();

        val symmetric = PropertyMapping.builder()
                .tfAttrName("mode")
                .propertyNames(new String[]{"isSymmetric"})
                .build();

        map.put("isSymmetric", symmetric);

        ret.put(tensorflowName(), map);
        return ret;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatypes for %s, got %s", getClass(), dataTypes);
        return Collections.singletonList(dataTypes.get(0));
    }

    /**
     * mirror_pad is a pure gather (helpers::mirrorPad): every output element copies one input
     * element, and an input element may be copied several times. The adjoint therefore sums g over
     * the output positions that read each input element. Running this same pad over the input's
     * flat positions yields, at each output position, the source it reads; scatter_add of g at those
     * sources is the exact VJP for every mode and padding, with runtime shapes. The integer
     * paddings input has no gradient.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable x = arg(0);
        SDVariable positions = sameDiff.range(sameDiff.constant(Nd4j.scalar(0L)),
                sameDiff.size(x).castTo(DataType.LONG), sameDiff.constant(Nd4j.scalar(1L)), DataType.LONG);
        SDVariable sources = new MirrorPad(sameDiff, sameDiff.reshape(positions, sameDiff.shape(x)), arg(1),
                iArgs()[0] != 0).outputVariable();
        SDVariable flatZeros = sameDiff.reshape(sameDiff.zerosLike(x), -1);
        SDVariable dx = sameDiff.scatterAdd(flatZeros, sameDiff.reshape(sources, -1),
                sameDiff.reshape(gradients.get(0), -1));
        return Arrays.asList(sameDiff.reshape(dx, sameDiff.shape(x)), sameDiff.zerosLike(arg(1)));
    }
}
