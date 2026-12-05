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
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Backward pass for DINOv2 Center and Sharpen.
 *
 * Given forward: y = softmax((x - c) / t)
 *   dL/dx = softmax_jacobian(y) * gradOutput / t
 *   dL/dc = -sum(dL/dx, axis=0)
 *
 * Inputs:
 *   0: input [batch, features]
 *   1: center [features]
 *   2: gradOutput (upstream gradient) [batch, features]
 *
 * Float args:
 *   0: temperature
 *
 * Outputs:
 *   0: dL/dInput [batch, features]
 *   1: dL/dCenter [features]
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class CenterAndSharpenBp extends DynamicCustomOp {

    private double temperature = 0.07;

    public CenterAndSharpenBp(SameDiff sameDiff, SDVariable input, SDVariable center,
                               SDVariable gradOutput, double temperature) {
        super(null, sameDiff, new SDVariable[]{input, center, gradOutput}, false);
        this.temperature = temperature;
        addTArgument(temperature);
    }

    @Override
    public String opName() {
        return "center_and_sharpen_bp";
    }

    /**
     * center_and_sharpen_bp (native: center_and_sharpen.cpp CUSTOM_OP_IMPL(center_and_sharpen_bp),
     * helpers::centerAndSharpenBp / centerAndSharpenInputGradient): with u = (x-c)/t, y = softmax(u,
     * axis=1), T = sum_axis1(y*g), z = y*(g-T) (the un-scaled softmax-Jacobian-vector product -
     * centerAndSharpenInputGradient divides exactly this by t), dLdInput = z/t and
     * dLdCenter = -sum_axis0(dLdInput). Both outputs are linear in z, so the combined upstream
     * sensitivity on z is e = (dX - broadcast(dC, axis=0))/t. Differentiating the softmax-Jacobian
     * z = y*(g-sum_axis1(y*g)) w.r.t. u with upstream e (same derivation as SoftmaxBp.doDiff, with
     * s renamed y and dy renamed g) gives dL2/du = z*(e-q) - y*p, q = sum_axis1(e*y), p = sum_axis1(e*z);
     * du/dx = 1/t and du/dc = -1/t (reduced over the batch axis, since c is shared across it).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable x = arg(0);
        SDVariable c = arg(1);
        SDVariable g = arg(2);
        SDVariable dX = grad.get(0);
        SDVariable dC = grad.get(1);

        SDVariable y = sameDiff.nn().softmax(x.sub(c).div(temperature), 1);
        SDVariable rowDot = y.mul(g).sum(true, 1);
        SDVariable z = y.mul(g.sub(rowDot));

        SDVariable e = dX.sub(dC).div(temperature);
        SDVariable q = e.mul(y).sum(true, 1);
        SDVariable p = e.mul(z).sum(true, 1);

        SDVariable dLdu = z.mul(e.sub(q)).sub(y.mul(p));
        SDVariable dLdx = dLdu.div(temperature);
        SDVariable dLdc = dLdu.sum(false, 0).mul(-1.0 / temperature);
        SDVariable dLdg = y.mul(e.sub(q));

        return Arrays.asList(dLdx, dLdc, dLdg);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1));
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }
}
