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

package org.nd4j.linalg.api.ops.impl.scalar;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class RectifiedLinearDerivative extends DynamicCustomOp {

    public RectifiedLinearDerivative(){ }

    public RectifiedLinearDerivative(SameDiff sd, SDVariable input, SDVariable gradient){
        super(sd, new SDVariable[]{input, gradient});
    }

    public RectifiedLinearDerivative(@NonNull INDArray input, @NonNull INDArray gradient, INDArray output) {
        this(input, gradient, output, 0.0);
    }

    public RectifiedLinearDerivative(@NonNull INDArray input, @NonNull INDArray gradient) {
        this(input, gradient, null, 0.0);
    }

    public RectifiedLinearDerivative(@NonNull INDArray input, @NonNull INDArray gradient, INDArray output, double scalar){
        super(new INDArray[]{input, gradient}, wrapOrNull(output));
        addTArgument(scalar);
    }

    @Override
    public String opName(){
        return "relu_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions
                .checkArgument(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatypes, got %s", dataTypes);
        // x's own type when it is floating, otherwise the gradient's floating type: native converts both to it
        return Collections.singletonList(ValueInputDataTypes.keyedOrJoinOfFloating(dataTypes.get(0), dataTypes));
    }

    /**
     * relu_bp (native: generic/nn/activations/relu.cpp CUSTOM_OP_IMPL(relu_bp), helpers::reluDerivative
     * in legacy_helper.cpp: {@code x > 0 ? y : 0}): gradX = eps * mask, mask = (x &gt; 0), a 0/1 constant
     * on each side of the kink (relu-family: f'' = 0 a.e., matching native's strict "&gt; 0" choice at
     * x = 0 exactly, which lands on the zero branch). So d(gradX)/dx = 0 and only eps carries a second
     * derivative, equal to the same mask the forward relu_bp used.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable mask = x.gt(0.0).castTo(x.dataType());
        SDVariable dEps = f1.get(0).mul(mask);
        return Arrays.asList(sameDiff.zerosLike(x), dEps);
    }
}
