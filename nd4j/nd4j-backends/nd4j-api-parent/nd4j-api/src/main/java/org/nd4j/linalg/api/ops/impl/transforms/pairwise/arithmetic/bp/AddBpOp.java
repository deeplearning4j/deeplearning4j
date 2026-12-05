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

public class AddBpOp extends BaseArithmeticBackpropOp {

    public AddBpOp() {}

    public AddBpOp(SameDiff sameDiff, SDVariable x, SDVariable y, SDVariable eps) {
        super(sameDiff, x,y,eps);
    }

    @Override
    public String opName() {
        return "add_bp";
    }

    /**
     * add_bp computes gradX = reduceToShape(eps, x), gradY = reduceToShape(eps, y) (native:
     * {@code helpers broadcastable/add.cpp CUSTOM_OP_IMPL(add_bp)}), neither of which depends on x or y
     * themselves, only on eps. So d(gradX)/dx = d(gradY)/dx = 0 (and symmetrically for y); only eps
     * carries a second derivative, which is the same broadcast-sum that produced gradX/gradY in the
     * first place, run in reverse (an ordinary broadcasting add of the two upstream gradients lands
     * back in eps's shape exactly like the forward add did for x and y).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable dEps = i_v.get(0).add(i_v.get(1));
        return Arrays.asList(sameDiff.zerosLike(arg(0)), sameDiff.zerosLike(arg(1)), dEps);
    }
}
