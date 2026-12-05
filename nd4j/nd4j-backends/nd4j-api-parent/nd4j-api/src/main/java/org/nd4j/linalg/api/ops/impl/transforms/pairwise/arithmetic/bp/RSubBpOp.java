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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;

import java.util.Arrays;
import java.util.List;

public class RSubBpOp extends BaseArithmeticBackpropOp {

    public RSubBpOp() {}

    public RSubBpOp(SameDiff sameDiff, SDVariable x, SDVariable y, SDVariable eps) {
        super(sameDiff, x,y,eps);
    }

    @Override
    public String opName() {
        return "reversesubtract_bp";
    }

    /**
     * reversesubtract computes y - x, so reversesubtract_bp: gradX = reduceToShape(-eps, x),
     * gradY = reduceToShape(eps, y) (native: broadcastable/reverse_subtract.cpp) - the mirror image of
     * subtract_bp. Neither gradient depends on x or y, so only eps carries a second derivative.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable dEps = i_v.get(1).sub(i_v.get(0));
        return Arrays.asList(sameDiff.zerosLike(arg(0)), sameDiff.zerosLike(arg(1)), dEps);
    }

    /**
     * dL/dx and dL/dy keep x's and y's types whenever they are floating; an integer or boolean operand's gradient takes
     * the joined floating type of x, y and eps (native reversesubtract_bp's shape function,
     * widened_gradient_operands.h). BaseArithmeticBackpropOp's FLOAT-or-DOUBLE rule is add/sub/mul/div_bp's.
     */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 3, "Expected exactly 3 input datatypes for %s, got input %s", getClass(), dataTypes);
        return JoinedFloatingOutputType.gradientsOf(dataTypes, 2);
    }
}
