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

public class ModBpOp extends BaseArithmeticBackpropOp {

    public ModBpOp() {}

    public ModBpOp(SameDiff sameDiff, SDVariable x, SDVariable y, SDVariable eps) {
        super(sameDiff, x,y,eps);
    }

    @Override
    public String opName() {
        return "mod_bp";
    }

    /**
     * gradX = sumToShape(eps, x), gradY = sumToShape(-eps*trunc(x/y), y).
     * The quotient is piecewise constant in x and y. Only eps has a nonzero
     * second-order VJP; broadcast the cotangents to its runtime shape before combining them.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable x = arg(0);
        SDVariable y = arg(1);
        SDVariable epsShape = sameDiff.shape(arg(2));
        SDVariable dX = sameDiff.broadcastTo(i_v.get(0), epsShape);
        SDVariable dY = sameDiff.broadcastTo(i_v.get(1), epsShape);
        SDVariable ratio = x.castTo(outputVariables()[0].dataType())
                .div(y.castTo(outputVariables()[0].dataType()));
        SDVariable quotient = sameDiff.math().sign(ratio).mul(sameDiff.math().floor(sameDiff.math().abs(ratio)));
        SDVariable dEps = dX.sub(dY.mul(quotient));
        return Arrays.asList(sameDiff.zerosLike(x), sameDiff.zerosLike(y), dEps);
    }
}
