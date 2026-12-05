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

import java.util.Arrays;
import java.util.List;

public class MulBpOp extends BaseArithmeticBackpropOp {

    /**
     * multiply_bp: gradX = reduceToShape(y*eps, x), gradY = reduceToShape(x*eps, y) (native:
     * broadcastable/multiply.cpp CUSTOM_OP_IMPL(multiply_bp), every shape branch). Differentiating
     * again: d(gradX)/dx = 0, d(gradX)/dy = reduceToShape(eps, .), d(gradX)/deps = reduceToShape(y, .);
     * symmetrically for gradY. The reduceToShape(T, x-or-y) step is exactly what AddBpOp(x, y, T)
     * computes for its two outputs (add_bp's gradX/gradY are plain broadcast-sum reductions of T to
     * x's and y's shapes), so it is reused here rather than re-deriving the broadcast-axis reduction.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable x = arg(0);
        SDVariable y = arg(1);
        SDVariable eps = arg(2);
        SDVariable dX = i_v.get(0);
        SDVariable dY = i_v.get(1);

        SDVariable dLdx = new AddBpOp(sameDiff, x, y, dY.mul(eps)).outputs().get(0);
        SDVariable dLdy = new AddBpOp(sameDiff, x, y, dX.mul(eps)).outputs().get(1);
        SDVariable dLdEps = dX.mul(y).add(dY.mul(x));
        return Arrays.asList(dLdx, dLdy, dLdEps);
    }

    public MulBpOp() {}

    public MulBpOp(SameDiff sameDiff, SDVariable x, SDVariable y, SDVariable eps) {
        super(sameDiff, x,y,eps);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 3,
                "Expected exactly 3 input datatypes for %s, got input %s", getClass(), dataTypes);
        DataType gradType = dataTypes.contains(DataType.DOUBLE) ? DataType.DOUBLE : DataType.FLOAT;
        return Arrays.asList(gradType, gradType);
    }

    @Override
    public String opName() {
        return "multiply_bp";
    }
}
