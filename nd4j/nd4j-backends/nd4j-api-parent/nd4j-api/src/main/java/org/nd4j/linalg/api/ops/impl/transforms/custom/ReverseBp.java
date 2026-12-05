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

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class ReverseBp extends DynamicCustomOp {
    public ReverseBp(@NonNull SameDiff sameDiff, @NonNull SDVariable i_v, @NonNull SDVariable grad, @NonNull long... dimensions) {
        super(sameDiff, new SDVariable[]{i_v, grad});
        this.dimensions = dimensions;
        addIArgument(dimensions);
    }


    @Override
    public void configureFromArguments() {
        dimensions = iArgs();
    }

    @Override
    public String opName() {
        return "reverse_bp";
    }


    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(inputDataTypes.get(0));
    }

    /**
     * reverse_bp(x, grad) = reverse(grad, dimensions): it reverses only the gradient array
     * along {@code dimensions}, independent of x's value (x only fixes shape/dtype). Reversal
     * is a linear, self-inverse permutation, so its own derivative is 0 w.r.t. x and reverse
     * applied again (the forward {@code Reverse} op) w.r.t. grad.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable dZ = f1.get(0);
        SDVariable dLdx = sameDiff.zerosLike(x);
        SDVariable dLdGrad = new Reverse(sameDiff, dZ, dimensions).outputVariable();
        return Arrays.asList(dLdx, dLdGrad);
    }
}
