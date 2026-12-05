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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.common.base.Preconditions;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

import lombok.NonNull;


@NoArgsConstructor
public class CReluBp extends DynamicCustomOp {

    public CReluBp(SameDiff sd, SDVariable input, SDVariable epsilonNext) {
        super(sd, new SDVariable[]{input, epsilonNext});
    }

    public CReluBp(@NonNull INDArray input, @NonNull INDArray epsilonNext, INDArray output) {
        super(new INDArray[]{input, epsilonNext}, wrapOrNull(output));
    }


    @Override
    public String opName() {
        return "crelu_bp";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions
                .checkArgument(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatypes, got %s", dataTypes);
        Preconditions.checkArgument(dataTypes.get(0).isFPType(), "Input datatype must be floating point, got %s", dataTypes);

        return Collections.singletonList(dataTypes.get(0));
    }

    /**
     * crelu_bp(x,g) = g1*mask(x&gt;0) - g2*mask(x&lt;0), g1/g2 the two halves of g (shape
     * [...,2D]) along the last axis, output shape [...,D] matching x. Both masks are step
     * functions of x, 0 derivative a.e., so dL/dx = 0. dL/dg reconstructs g's [...,2D] layout
     * via the same split point: its first half is dZ*mask(x&gt;0), second half is
     * -dZ*mask(x&lt;0).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable dZ = f1.get(0);
        SDVariable mask1 = x.gt(0.0).castTo(x.dataType());
        SDVariable mask2 = x.lt(0.0).castTo(x.dataType());
        SDVariable dLdx = sameDiff.zerosLike(x);
        SDVariable g1Grad = dZ.mul(mask1);
        SDVariable g2Grad = dZ.mul(mask2).mul(-1.0);
        SDVariable dLdg = sameDiff.concat(-1, g1Grad, g2Grad);
        return Arrays.asList(dLdx, dLdg);
    }
}
