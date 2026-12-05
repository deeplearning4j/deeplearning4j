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

public class DivBpOp extends BaseArithmeticBackpropOp {

    public DivBpOp() {}

    public DivBpOp(SameDiff sameDiff, SDVariable x, SDVariable y, SDVariable eps) {
        super(sameDiff, x,y,eps);
    }

    @Override
    public String opName() {
        return "divide_bp";
    }

    /**
     * divide_bp: gradX = reduceToShape(eps/y, x), gradY = reduceToShape(-eps*x/y^2, y) (native:
     * broadcastable/divide.cpp CUSTOM_OP_IMPL(divide_bp), every shape branch). Differentiating again
     * (y appears in both outputs, so cross terms exist) and reusing AddBpOp(x, y, T) as the existing
     * broadcast-sum reduction of T to x's/y's shape, exactly as MulBpOp does.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable x = arg(0);
        SDVariable y = arg(1);
        SDVariable eps = arg(2);
        SDVariable dX = i_v.get(0);
        SDVariable dY = i_v.get(1);

        SDVariable ySq = y.mul(y);
        SDVariable yCube = ySq.mul(y);

        SDVariable rawForDx = dY.mul(eps).div(ySq).neg();
        SDVariable rawForDy = dX.mul(eps).div(ySq).neg().add(dY.mul(eps).mul(x).mul(2.0).div(yCube));

        SDVariable dLdx = new AddBpOp(sameDiff, x, y, rawForDx).outputs().get(0);
        SDVariable dLdy = new AddBpOp(sameDiff, x, y, rawForDy).outputs().get(1);
        SDVariable dLdEps = dX.div(y).sub(dY.mul(x).div(ySq));
        return Arrays.asList(dLdx, dLdy, dLdEps);
    }
}
