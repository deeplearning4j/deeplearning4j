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

import java.util.Arrays;
import java.util.List;

public class RDivBpOp extends BaseArithmeticBackpropOp {

    public RDivBpOp() {}

    public RDivBpOp(SameDiff sameDiff, SDVariable x, SDVariable y, SDVariable eps) {
        super(sameDiff, x,y,eps);
    }

    @Override
    public String opName() {
        return "reversedivide_bp";
    }

    /**
     * reversedivide computes y / x, so reversedivide_bp: gradX = reduceToShape(-eps*y/x^2, x),
     * gradY = reduceToShape(eps/x, y) (native: broadcastable/reverse_divide.cpp) - divide_bp with x
     * and y swapped. Reuses AddBpOp(x, y, T) as the existing broadcast-sum reduction, as DivBpOp does.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable x = arg(0);
        SDVariable y = arg(1);
        SDVariable eps = arg(2);
        SDVariable dX = i_v.get(0);
        SDVariable dY = i_v.get(1);

        SDVariable xSq = x.mul(x);
        SDVariable xCube = xSq.mul(x);

        SDVariable rawForDy = dX.mul(eps).div(xSq).neg();
        SDVariable rawForDx = dX.mul(eps).mul(y).mul(2.0).div(xCube).sub(dY.mul(eps).div(xSq));

        SDVariable dLdx = new AddBpOp(sameDiff, x, y, rawForDx).outputs().get(0);
        SDVariable dLdy = new AddBpOp(sameDiff, x, y, rawForDy).outputs().get(1);
        SDVariable dLdEps = dY.div(x).sub(dX.mul(y).div(xSq));
        return Arrays.asList(dLdx, dLdy, dLdEps);
    }
}
