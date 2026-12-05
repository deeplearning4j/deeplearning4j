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
package org.nd4j.linalg.api.ops.custom;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class Lu extends DynamicCustomOp {
    private DataType indexDataType;

    public Lu(INDArray input) {
        addInputArgument(input);
    }

    public Lu(SameDiff sameDiff, SDVariable input) {
        super(sameDiff, new SDVariable[]{input});
    }

    @Override
    public String opName() {
        return "lu";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable[] factors = outputVariables();
        SDVariable packed = factors[0];
        SDVariable zero = sameDiff.constant(0L);
        SDVariable all = sameDiff.constant(-1L);
        SDVariable identity = GradientMatrixSupport.identity(sameDiff, packed);
        SDVariable diagonal = GradientMatrixSupport.band(sameDiff, packed, zero, zero);
        SDVariable l = GradientMatrixSupport.band(sameDiff, packed, all, zero).sub(diagonal).add(identity);
        SDVariable u = GradientMatrixSupport.band(sameDiff, packed, zero, all);
        SDVariable g = gradients.get(0);
        SDVariable gl = GradientMatrixSupport.band(sameDiff, g, all, zero)
                .sub(GradientMatrixSupport.band(sameDiff, g, zero, zero));
        SDVariable gu = GradientMatrixSupport.band(sameDiff, g, zero, all);
        SDVariable lm = sameDiff.linalg().matmul(GradientMatrixSupport.transpose(sameDiff, l), gl);
        SDVariable um = sameDiff.linalg().matmul(gu, GradientMatrixSupport.transpose(sameDiff, u));
        SDVariable middle = GradientMatrixSupport.band(sameDiff, lm, all, zero)
                .sub(GradientMatrixSupport.band(sameDiff, lm, zero, zero))
                .add(GradientMatrixSupport.band(sameDiff, um, zero, all));
        SDVariable left = sameDiff.linalg().triangularSolve(l, middle, true, true);
        SDVariable dpa = GradientMatrixSupport.transpose(sameDiff, sameDiff.linalg().triangularSolve(u,
                GradientMatrixSupport.transpose(sameDiff, left), false, false));
        SDVariable columns = sameDiff.range(sameDiff.constant(0L), sameDiff.sizeAt(arg(), -1),
                sameDiff.constant(1L), DataType.INT64);
        SDVariable permutation = sameDiff.expandDims(factors[1].castTo(DataType.INT64), -1)
                .eq(columns).castTo(arg().dataType());
        return Collections.singletonList(sameDiff.linalg().matmul(
                GradientMatrixSupport.transpose(sameDiff, permutation), dpa));
    }

    @Override
    public String tensorflowName() {
        return "Lu";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        return Arrays.asList(inputDataTypes.get(0), indexDataType == null ? DataType.INT32 : indexDataType);
    }
}
