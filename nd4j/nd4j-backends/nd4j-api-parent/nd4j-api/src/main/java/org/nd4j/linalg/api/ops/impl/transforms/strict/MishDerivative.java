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

public class MishDerivative extends BaseTransformStrictOp {
    public MishDerivative(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2) {
        super(sameDiff, i_v1, i_v2);
    }

    public MishDerivative(SameDiff sameDiff, SDVariable i_v1, SDVariable i_v2, boolean inPlace) {
        super(sameDiff, i_v1, i_v2, inPlace);
    }

    public MishDerivative(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
    }

    public MishDerivative() {}

    public MishDerivative(INDArray x, INDArray z) {
        super(x, z);
    }

    public MishDerivative(INDArray x) {
        super(x);
    }

    @Override
    public int opNum() {
        return 58;
    }

    @Override
    public String opName() {
        return "_mishderivative";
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
     * mishderivative computes f(x) = t + x*(1-t^2)*sig, t=tanh(softplus(x)), sig=sigmoid(x),
     * directly (unary - this op is itself the derivative of {@code mish}, not an eps-scaled
     * backward op). Its own derivative is d/dx[f(x)] = (1-t^2)*sig*(2+x*(1-sig*(1+2*t))).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable dZ = f1.get(0);
        SDVariable sig = sameDiff.nn.sigmoid(x);
        SDVariable t = sameDiff.math.tanh(sameDiff.nn.softplus(x));
        SDVariable sech2 = t.mul(t).rsub(1.0);
        SDVariable onePlus2t = t.mul(2.0).add(1.0);
        SDVariable inner = sig.mul(onePlus2t).rsub(1.0);
        SDVariable bracket = x.mul(inner).add(2.0);
        SDVariable ret = dZ.mul(sech2).mul(sig).mul(bracket);
        return Collections.singletonList(ret);
    }
}
