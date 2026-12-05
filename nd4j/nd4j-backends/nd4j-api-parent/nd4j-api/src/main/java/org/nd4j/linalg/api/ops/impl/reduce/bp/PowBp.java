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

package org.nd4j.linalg.api.ops.impl.reduce.bp;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.transforms.BaseDynamicTransformOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;

import java.util.Arrays;
import java.util.List;

@NoArgsConstructor
public class PowBp extends BaseDynamicTransformOp {

    public PowBp(SameDiff sameDiff, SDVariable x, SDVariable y, SDVariable dLdz) {
        super(sameDiff,new SDVariable[]{x,y,dLdz}, false);
    }

    public PowBp(INDArray x, INDArray y, INDArray dLdz,
                 INDArray dLdx, INDArray dLdy) {
        super(new INDArray[]{x,y, dLdz}, new INDArray[]{dLdx, dLdy});
    }

    @Override
    public String opName() {
        return "Pow_bp";
    }

    @Override
    public boolean isInplaceCall() {
        return false;
    }

    @Override
    public List<DataBuffer> calculateOutputShapeFromInputs(OpContext oc) {
        // PowBp produces 2 outputs (gradient for x and y).
        // Parent BaseDynamicTransformOp returns only 1 shape.
        // Return null to fall through to C++ shape function.
        return null;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes){
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 3, "Expected exactly 3 input datatypes for %s, got input %s", getClass(), dataTypes);
        // Widen only (native Pow_bp, widened_gradient_operands.h): dL/dx and dL/dy keep x's and y's types when they
        // are floating; an integer operand's gradient takes the joined floating type of x, y and dL/dz.
        return JoinedFloatingOutputType.gradientsOf(dataTypes, 2);
    }

    /**
     * Pow_bp (pow.cpp:70-120) is dLdx=reduce(A*dLdz,to x shape), dLdy=reduce(B*dLdz,to y shape),
     * A=y*x^(y-1), B=x^y*log(x) (both broadcast-shaped). dA/dx=y*(y-1)*x^(y-2), dB/dy=B*log(x), and
     * dA/dy=dB/dx=x^(y-1)*(1+y*log(x)) (equal mixed partials of x^y, cross-checked independently).
     * Given upstream (uX on dLdx, uY on dLdy): dL/d(dLdz)=A*uX+B*uY (already dLdz-shaped); the
     * pre-reduction contribution to x is (uX*dLdz)*dAdx+(uY*dLdz)*dBdx, to y is
     * (uX*dLdz)*dAdy+(uY*dLdz)*dBdy, each then reduced to x's/y's shape via the same broadcast-reduce
     * AddBpOp provides for its own two operands (reused here purely for that broadcast-axis reduction).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable y = arg(1);
        SDVariable dLdz = arg(2);
        SDVariable uX = grad.get(0);
        SDVariable uY = grad.get(1);

        SDVariable logX = sameDiff.math().log(x);
        SDVariable yMinus1 = y.sub(1.0);
        SDVariable xPowYMinus1 = sameDiff.math().pow(x, yMinus1);
        SDVariable a = y.mul(xPowYMinus1);
        SDVariable b = sameDiff.math().pow(x, y).mul(logX);
        SDVariable dAdx = y.mul(yMinus1).mul(sameDiff.math().pow(x, y.sub(2.0)));
        SDVariable dAdyEqDBdx = xPowYMinus1.mul(y.mul(logX).add(1.0));
        SDVariable dBdy = b.mul(logX);

        SDVariable dLdA = uX.mul(dLdz);
        SDVariable dLdB = uY.mul(dLdz);

        SDVariable thingForX = dLdA.mul(dAdx).add(dLdB.mul(dAdyEqDBdx));
        SDVariable thingForY = dLdA.mul(dAdyEqDBdx).add(dLdB.mul(dBdy));

        SDVariable dLdx = new AddBpOp(sameDiff, x, y, thingForX).outputs().get(0);
        SDVariable dLdy = new AddBpOp(sameDiff, x, y, thingForY).outputs().get(1);
        SDVariable dLdzGrad = a.mul(uX).add(b.mul(uY));

        return Arrays.asList(dLdx, dLdy, dLdzGrad);
    }
}
