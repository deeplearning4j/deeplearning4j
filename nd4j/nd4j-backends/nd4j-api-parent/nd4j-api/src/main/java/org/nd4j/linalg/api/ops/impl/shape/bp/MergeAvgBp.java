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
package org.nd4j.linalg.api.ops.impl.shape.bp;

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.apache.commons.lang3.ArrayUtils;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;


@NoArgsConstructor
public class MergeAvgBp extends DynamicCustomOp {

    public MergeAvgBp(SameDiff sameDiff, @NonNull SDVariable[] inputs, @NonNull SDVariable gradO) {
        super("mergeavg_bp", sameDiff, ArrayUtils.add(inputs, gradO));
    }

    @Override
    public String opName() {
        return "mergeavg_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // Native mergeavg_bp: a floating input's gradient keeps the input's type; any other takes dL/dz's floating
        // type (DataTypeUtils::pickFloatingType: dL/dz's own when floating, else the default floating type).
        DataType gradient = inputDataTypes.get(inputDataTypes.size() - 1);
        DataType floating = gradient.isFPType() ? gradient : Nd4j.defaultFloatingPointType();
        ArrayList<DataType> list = new ArrayList<>();
        for (int i = 0; i < inputDataTypes.size() - 1; i++) {
            DataType input = inputDataTypes.get(i);
            list.add(input.isFPType() ? input : floating);
        }
        return list;
    }

    @Override
    public int getNumOutputs() {
        return args().length - 1;
    }

    /**
     * mergeavg_bp writes {@code gradient / numArgs} to every output, independent of the inputs'
     * values (the native kernel never reads them). The adjoint of that broadcast-and-scale is
     * summing the upstream gradients and scaling by the same {@code 1/numArgs}.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        int n = getNumOutputs();
        SDVariable sum = i_v.get(0);
        for (int i = 1; i < n; i++) {
            sum = sum.add(i_v.get(i));
        }
        SDVariable dGradOut = sum.div((double) n);
        List<SDVariable> ret = new ArrayList<>(n + 1);
        for (int i = 0; i < n; i++) {
            ret.add(sameDiff.zerosLike(arg(i)));
        }
        ret.add(dGradOut);
        return ret;
    }

}