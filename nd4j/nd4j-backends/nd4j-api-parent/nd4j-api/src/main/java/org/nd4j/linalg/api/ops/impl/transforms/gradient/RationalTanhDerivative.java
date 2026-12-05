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

package org.nd4j.linalg.api.ops.impl.transforms.gradient;


import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformStrictOp;

import java.util.Collections;
import java.util.List;

@Deprecated
public class RationalTanhDerivative extends BaseTransformStrictOp {
    public RationalTanhDerivative(SameDiff sameDiff, SDVariable in, boolean inPlace) {
        super(sameDiff, in, inPlace);
    }

    public RationalTanhDerivative() {}

    public RationalTanhDerivative(INDArray x, INDArray z) {
        super(x, z);
    }

    public RationalTanhDerivative(INDArray x) {
        super(x);
    }

    @Override
    public int opNum() {
        return 11;
    }

    @Override
    public String opName() {
        return "rational_tanh_derivative";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }


    private static final double C1 = 2.0 / 3.0;
    private static final double C2 = 1.7159;
    private static final double C3 = 1.41645;

    /**
     * rational_tanh_derivative computes f(x) = C2*C1*h(u), u=C1*x, h(u)=N(u)/a(u)^2, a(u) =
     * 1+|u|+u^2+C3*u^4, N(u) = 1+sg(u)*b(u), b(u) = 2u+4*C3*u^3 (native: ops.h
     * RationalTanhDerivative; this op is itself the derivative of RationalTanh). Differentiating
     * again: a'(u) = sg(u)+b(u) (the |u| kink treated as locally constant), b'(u) = 2+12*C3*u^2,
     * N'(u) = sg(u)*b'(u) (sg's own kink treated as locally constant), and
     * h'(u) = N'(u)/a(u)^2 - 2*N(u)*a'(u)/a(u)^3, so f'(x) = C2*C1^2*h'(u).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg();
        SDVariable dZ = f1.get(0);

        SDVariable u = x.mul(C1);
        SDVariable absU = sameDiff.math.abs(u);
        SDVariable u2 = u.mul(u);
        SDVariable u3 = u2.mul(u);
        SDVariable u4 = u2.mul(u2);
        SDVariable sg = sameDiff.math.sign(u);

        SDVariable a = absU.add(u2).add(u4.mul(C3)).add(1.0);
        SDVariable b = u.mul(2.0).add(u3.mul(4.0 * C3));
        SDVariable aPrime = sg.add(b);
        SDVariable bPrime = u2.mul(12.0 * C3).add(2.0);
        SDVariable nVal = sg.mul(b).add(1.0);
        SDVariable nPrime = sg.mul(bPrime);

        SDVariable a2 = a.mul(a);
        SDVariable a3 = a2.mul(a);
        SDVariable hPrime = nPrime.div(a2).sub(nVal.mul(aPrime).mul(2.0).div(a3));

        SDVariable fPrime = hPrime.mul(C2 * C1 * C1);
        SDVariable ret = dZ.mul(fPrime);
        return Collections.singletonList(ret);
    }
}
