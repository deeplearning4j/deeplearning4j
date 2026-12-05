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
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.ArrayList;
import java.util.List;


@NoArgsConstructor
public class MergeMaxBp extends DynamicCustomOp {

    public MergeMaxBp(SameDiff sameDiff, @NonNull SDVariable[] inputs, @NonNull SDVariable gradO) {
        super("mergemax_bp", sameDiff, ArrayUtils.add(inputs, gradO));
    }

    @Override
    public String opName() {
        return "mergemax_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        // Native mergemax_bp: gradient i is dL/dz routed to input i, in input i's type widened where that type would
        // truncate or wrap it (operand_gradient_type.h).
        DataType gradient = inputDataTypes.get(inputDataTypes.size() - 1);
        List<DataType> list = new ArrayList<>();
        for (int i = 0; i < inputDataTypes.size() - 1; i++) {
            list.add(JoinedFloatingOutputType.operandGradientOf(inputDataTypes.get(i), gradient));
        }
        return list;
    }

    @Override
    public int getNumOutputs(){
        return args().length - 1;
    }

    /**
     * mergemax_bp routes the gradient, whole, to exactly one winning input per element (native's
     * sd_mergeMaxWins: strict {@code >}, ties keep the earliest input - see templatemath.h), zero to
     * every other input; the winner is decided purely by the inputs' values, not by the gradient.
     * Re-running this same op with a ones-shaped gradient recovers that per-input 0/1 selection mask
     * directly from native (exact tie convention included) without recomputing it by hand; the
     * adjoint of the resulting per-input broadcast-and-mask is a mask-weighted sum of the upstream
     * gradients back into the single gradOut slot. The mask is a fixed (data-dependent) selector, so
     * it carries no further gradient back to the inputs (same "f''=0 a.e. at the kink" convention as
     * the ReLU family).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        int n = getNumOutputs();
        SDVariable[] inputs = new SDVariable[n];
        for (int i = 0; i < n; i++) {
            inputs[i] = arg(i);
        }
        SDVariable gradOut = arg(n);
        SDVariable[] unitMask = new MergeMaxBp(sameDiff, inputs, sameDiff.onesLike(gradOut)).outputVariables();

        SDVariable dGradOut = i_v.get(0).mul(unitMask[0]);
        for (int i = 1; i < n; i++) {
            dGradOut = dGradOut.add(i_v.get(i).mul(unitMask[i]));
        }

        List<SDVariable> ret = new ArrayList<>(n + 1);
        for (int i = 0; i < n; i++) {
            ret.add(sameDiff.zerosLike(inputs[i]));
        }
        ret.add(dGradOut);
        return ret;
    }
}
