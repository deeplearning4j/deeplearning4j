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
public class GELUDerivative extends BaseTransformStrictOp {

    public GELUDerivative(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
    }

    public GELUDerivative() {}

    public GELUDerivative(INDArray x, INDArray z) {
        super(x, z);
    }

    public GELUDerivative(INDArray x) {
        super(x);
    }

    @Override
    public int opNum() {
        return 54;
    }

    @Override
    public String opName() {
        return "_geluderivative";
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
     * geluderivative computes f(x) = s*(1+c*x*(1-s)), s=sigmoid(c*x), c=1.702 (the fast-GELU
     * sigmoid-approximation scale), directly (unary - this op is itself the derivative of
     * {@code gelu}, not an eps-scaled backward op). Its own derivative is
     * d/dx[f(x)] = c*s*(1-s)*(2+c*x*(1-2*s)).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable dZ = f1.get(0);
        double c = 1.702;
        SDVariable cx = x.mul(c);
        SDVariable s = sameDiff.nn.sigmoid(cx);
        SDVariable sigDeriv = s.mul(s.rsub(1.0));
        SDVariable oneMinus2s = s.mul(-2.0).add(1.0);
        SDVariable inner = cx.mul(oneMinus2s).add(2.0);
        SDVariable ret = dZ.mul(sigDeriv).mul(inner).mul(c);
        return Collections.singletonList(ret);
    }
}
