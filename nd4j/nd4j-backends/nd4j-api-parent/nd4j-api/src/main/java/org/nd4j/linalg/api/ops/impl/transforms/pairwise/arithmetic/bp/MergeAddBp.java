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
package org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp;

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.apache.commons.lang3.ArrayUtils;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.ArrayList;
import java.util.List;

@NoArgsConstructor
public class MergeAddBp extends DynamicCustomOp {

    public MergeAddBp(SameDiff sameDiff, @NonNull SDVariable[] inputs, @NonNull SDVariable gradO) {
        super("mergeadd_bp", sameDiff, ArrayUtils.add(inputs, gradO));
    }

    @Override
    public String opName() {
        return "mergeadd_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // Native mergeadd_bp: gradient i is dL/dz in input i's type, widened where that type would truncate or wrap
        // it (operand_gradient_type.h).
        DataType gradient = inputDataTypes.get(inputDataTypes.size() - 1);
        ArrayList<DataType> list = new ArrayList<>();
        for (int i = 0; i < inputDataTypes.size() - 1; i++)
            list.add(JoinedFloatingOutputType.operandGradientOf(inputDataTypes.get(i), gradient));
        return list;
    }

    @Override
    public int getNumOutputs(){
        return args().length - 1;
    }

    /**
     * mergeadd_bp (native: transforms/merge_add.cpp CUSTOM_OP_IMPL(mergeadd_bp), helpers::mergeAddBp)
     * broadcasts the single incoming gradient unchanged to every one of its N outputs: gradient_i =
     * eps for every i, shape-preserving, no reduction. None of the gradients depend on any x_i, so
     * every d(gradient_i)/d(x_j) is zero; only eps carries a second derivative, equal to the sum of
     * every upstream gradient (each output's "+1" coefficient contributes its own upstream term).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        int numInputs = args().length - 1;
        List<SDVariable> ret = new ArrayList<>(numInputs + 1);
        SDVariable dEps = i_v.get(0);
        for (int i = 1; i < i_v.size(); i++) {
            dEps = dEps.add(i_v.get(i));
        }
        for (int i = 0; i < numInputs; i++) {
            ret.add(sameDiff.zerosLike(arg(i)));
        }
        ret.add(dEps);
        return ret;
    }
}
