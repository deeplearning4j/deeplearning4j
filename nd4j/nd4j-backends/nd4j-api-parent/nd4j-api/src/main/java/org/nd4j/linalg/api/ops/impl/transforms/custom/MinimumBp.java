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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

@NoArgsConstructor
public class MinimumBp extends DynamicCustomOp {

    public MinimumBp(@NonNull SameDiff sameDiff, @NonNull SDVariable x, @NonNull SDVariable y, @NonNull SDVariable gradO) {
        super("minimum_bp", sameDiff, new SDVariable[]{x, y, gradO});
    }

    @Override
    public String opName() {
        return "minimum_bp";
    }

    /**
     * minimum_bp computes [gradX, gradY] = [gradO*maskX, gradO*maskY], maskX = (x&lt;y ? 1 :
     * 0) + 0.5*(x==y), maskY = (y&lt;x ? 1 : 0) + 0.5*(x==y) (shareOfGradient's tie convention
     * in minimax.cpp, with lessThan/greaterThan swapped relative to maximum_bp). Both masks are
     * step functions of (x,y), 0 derivative a.e., so only d/dgradO survives.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable x = arg(0);
        SDVariable y = arg(1);
        SDVariable dZ0 = i_v.get(0);
        SDVariable dZ1 = i_v.get(1);

        SDVariable tie = x.eq(y).castTo(x.dataType()).mul(0.5);
        SDVariable maskX = x.lt(y).castTo(x.dataType()).add(tie);
        SDVariable maskY = y.lt(x).castTo(x.dataType()).add(tie);

        SDVariable dLdx = sameDiff.zerosLike(x);
        SDVariable dLdy = sameDiff.zerosLike(y);
        SDVariable dLdGradO = dZ0.mul(maskX).add(dZ1.mul(maskY));
        return Arrays.asList(dLdx, dLdy, dLdGradO);
    }

    /**
     * dL/dx and dL/dy keep x's and y's types whenever they are floating; an integer or boolean operand's gradient takes
     * the joined floating type of x, y and gradO (native minimum_bp's shape function, widened_gradient_operands.h).
     */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return JoinedFloatingOutputType.gradientsOf(inputDataTypes, 2);
    }
}
