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

package org.nd4j.linalg.api.ops.impl.transforms.strict;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformStrictOp;

import java.util.Collections;
import java.util.List;

/**
 * GELU derivative
 *
 * @author Adam Gibson
 */
public class PreciseGELUDerivative extends BaseTransformStrictOp {

    public PreciseGELUDerivative(SameDiff sameDiff, SDVariable i_v, boolean inPlace, boolean precise) {
        super(sameDiff, i_v, inPlace);
    }

    public PreciseGELUDerivative() {}

    public PreciseGELUDerivative(INDArray x, INDArray z) {
        super(x, z);
    }

    public PreciseGELUDerivative(INDArray x) {
        super(x);
    }

    @Override
    public int opNum() {
        return 56;
    }

    @Override
    public String opName() {
        return "_precise_geluderivative";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    /**
     * precise_geluderivative computes f(x) = 0.5*(1+tanh(u)) + x*a*(1-tanh(u)^2),
     * u = a*x+b*x^3, a=sqrt(2/pi), b=a*0.044715 (the tanh-approximation GELU constants),
     * directly (unary - this op is itself the derivative of {@code precise_gelu}, not an
     * eps-scaled backward op). Its own derivative, with t=tanh(u) and u'=a+3*b*x^2, is
     * d/dx[f(x)] = (1-t^2)*(u' - x*t*u'^2 + 3*b*x^2).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable dZ = f1.get(0);
        double a = 0.79788456080286535587989211986876;
        double b = a * 0.044715;
        SDVariable x2 = x.mul(x);
        SDVariable x3 = x2.mul(x);
        SDVariable u = x.mul(a).add(x3.mul(b));
        SDVariable uPrime = x2.mul(3.0 * b).add(a);
        SDVariable t = sameDiff.math.tanh(u);
        SDVariable sech2 = t.mul(t).rsub(1.0);
        SDVariable threeBX2 = x2.mul(3.0 * b);
        SDVariable xtuprime2 = x.mul(t).mul(uPrime).mul(uPrime);
        SDVariable bracket = uPrime.add(threeBX2).sub(xtuprime2);
        SDVariable ret = dZ.mul(sech2).mul(bracket);
        return Collections.singletonList(ret);
    }
}
