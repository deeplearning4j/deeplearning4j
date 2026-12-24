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

import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Fused GELU activation with element-wise multiply (GEGLU).
 *
 * Computes: output = gelu(gate) * up
 *
 * Used in GPT-NeoX, Phi, and other GEGLU architectures.
 *
 * Inputs:
 *   0: gate [batch, ..., dim] — gate projection output
 *   1: up   [batch, ..., dim] — up projection output (same shape)
 *
 * Output:
 *   0: result [batch, ..., dim]
 *
 * Integer args:
 *   0: useTanhApprox (0=exact GELU, 1=tanh approximation, default: 0)
 */
@NoArgsConstructor
public class GeluAndMul extends DynamicCustomOp {

    @Getter private int useTanhApprox = 0;

    public GeluAndMul(INDArray gate, INDArray up) {
        this(gate, up, false);
    }

    public GeluAndMul(INDArray gate, INDArray up, boolean useTanhApprox) {
        super(new INDArray[]{gate, up}, null);
        this.useTanhApprox = useTanhApprox ? 1 : 0;
        addIArgument((long) this.useTanhApprox);
    }

    public GeluAndMul(SameDiff sd, SDVariable gate, SDVariable up, boolean useTanhApprox) {
        this(sd, gate, up, useTanhApprox, null);
    }

    public GeluAndMul(SameDiff sd, SDVariable gate, SDVariable up, boolean useTanhApprox, DataType outputDataType) {
        super(null, sd, new SDVariable[]{gate, up}, false);
        this.useTanhApprox = useTanhApprox ? 1 : 0;
        addIArgument((long) this.useTanhApprox);
        if (outputDataType != null) {
            addDArgument(outputDataType);
        }
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() > 0) this.useTanhApprox = iArguments.get(0).intValue();
    }

    @Override
    public String opName() {
        return "gelu_and_mul";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        if (dArguments != null && !dArguments.isEmpty()) {
            return Collections.singletonList(dArguments.get(0));
        }
        return Collections.singletonList(inputDataTypes.get(0));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    /**
     * gelu_and_mul (native: {@code activation_mul_ops.cpp:95 -> helpers::geluAndMul} /
     * geluTanhAndMul, cpu loops helpers/cpu/activation_mul.cpp:147 and :173) computes
     * out = gelu(gate)*up with
     *   exact:  gelu(g) = 0.5*g*(1 + erf(g/sqrt(2)))
     *   tanh:   gelu(g) = 0.5*g*(1 + tanh(sqrt(2/pi)*(g + 0.044715*g^3)))
     * So with h(g) = gelu(g), h'(g) is
     *   exact:  0.5*(1 + erf(g/sqrt(2))) + g*exp(-g^2/2)/(sqrt(2*pi))
     *   tanh:   0.5*(1 + t) + 0.5*g*(1 - t^2)*sqrt(2/pi)*(1 + 3*0.044715*g^2), t = tanh(...)
     * and dUp = g*h(gate), dGate = g*up*h'(gate).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable gate = arg(0);
        SDVariable up = arg(1);
        SDVariable g = gradients.get(0);
        SDVariable half = sameDiff.constant(0.5);
        SDVariable h;
        SDVariable hPrime;
        if (useTanhApprox != 0) {
            SDVariable c = sameDiff.constant(0.044715);
            SDVariable root2OverPi = sameDiff.math().sqrt(sameDiff.constant(2.0 / Math.PI));
            SDVariable inner = root2OverPi.mul(gate.add(c.mul(gate).mul(gate).mul(gate)));
            SDVariable t = sameDiff.math().tanh(inner);
            h = half.mul(gate).mul(t.add(1.0));
            SDVariable dtDg = t.mul(t).rsub(1.0).mul(root2OverPi).mul(c.mul(3.0).mul(gate).mul(gate).add(1.0));
            hPrime = half.mul(t.add(1.0)).add(half.mul(gate).mul(dtDg));
        } else {
            SDVariable invRoot2 = sameDiff.math().rsqrt(sameDiff.constant(2.0));
            SDVariable erfArg = gate.mul(invRoot2);
            SDVariable erf = sameDiff.math().erf(erfArg);
            h = half.mul(gate).mul(erf.add(1.0));
            SDVariable invRoot2Pi = sameDiff.constant(1.0 / Math.sqrt(2.0 * Math.PI));
            SDVariable gauss = sameDiff.math().exp(gate.mul(gate).mul(-0.5));
            hPrime = half.mul(erf.add(1.0)).add(gate.mul(invRoot2Pi).mul(gauss));
        }
        SDVariable dUp = g.mul(h);
        SDVariable dGate = g.mul(up).mul(hPrime);
        return Arrays.asList(dGate, dUp);
    }
}
