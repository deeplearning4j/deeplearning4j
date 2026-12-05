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

package org.nd4j.linalg.api.ops.impl.transforms.gradient;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.ValueInputDataTypes;

public class SeluBp extends DynamicCustomOp {

    public SeluBp(){ }

    public SeluBp(SameDiff sd, SDVariable input, SDVariable gradient){
        super(sd, new SDVariable[]{input, gradient});
    }

    public SeluBp(@NonNull INDArray input, @NonNull INDArray gradient, INDArray output){
        super(new INDArray[]{input, gradient}, wrapOrNull(output));
    }

    public SeluBp(@NonNull INDArray input, @NonNull INDArray gradient){
        this(input, gradient, null);
    }

    @Override
    public String opName(){
        return "selu_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions
                .checkArgument(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatypes, got %s", dataTypes);
        // x's own type when it is floating, otherwise the gradient's floating type: native converts both to it
        return Collections.singletonList(ValueInputDataTypes.keyedOrJoinOfFloating(dataTypes.get(0), dataTypes));
    }

    private static final double SELU_ALPHA = 1.6732632423543772848170429916717;
    private static final double SELU_LAMBDA = 1.0507009873554804934193349852946;

    /**
     * selu_bp computes z = gradient * mask(x), mask(x) = (x &gt; 0) ? lambda : alpha*lambda*exp(x).
     * As with elu_bp, this is smooth away from the kink at x=0: mask'(x) = 0 for x&gt;0 and
     * mask'(x) = alpha*lambda*exp(x) = mask(x) for x&lt;=0, i.e. mask'(x) = (x&lt;=0) * mask(x).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable g = arg(1);
        SDVariable dZ = f1.get(0);

        SDVariable gtMask = x.gt(0.0).castTo(x.dataType());
        SDVariable leMask = x.lte(0.0).castTo(x.dataType());
        SDVariable mask = gtMask.mul(SELU_LAMBDA).add(leMask.mul(sameDiff.math().exp(x)).mul(SELU_ALPHA * SELU_LAMBDA));

        SDVariable dLdx = dZ.mul(g).mul(leMask).mul(mask);
        SDVariable dLdg = dZ.mul(mask);
        return Arrays.asList(dLdx, dLdg);
    }
}
