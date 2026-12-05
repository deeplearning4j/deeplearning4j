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
public class RectifiedTanhDerivative extends BaseTransformStrictOp {
    public RectifiedTanhDerivative(SameDiff sameDiff, SDVariable in, boolean inPlace) {
        super(sameDiff, in, inPlace);
    }

    public RectifiedTanhDerivative() {}

    public RectifiedTanhDerivative(INDArray x, INDArray z) {
        super(x, z);
    }

    public RectifiedTanhDerivative(INDArray x) {
        super(x);
    }

    @Override
    public int opNum() {
        return 12;
    }

    @Override
    public String opName() {
        return "rectified_tanh_derivative";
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
     * rectified_tanh_derivative computes f'(x) = mask(x) = (x &gt; 0) ? 1-tanh(x)^2 : 0 directly
     * (unary - this op is itself the derivative of rectified tanh). Its own derivative is
     * mask'(x) = -2*tanh(x)*mask(x), which holds correctly on both sides since mask is already
     * 0 for x&lt;=0. The previous implementation returned null, crashing via IllegalStateException.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg();
        SDVariable dZ = f1.get(0);

        SDVariable gtMask = x.gt(0.0).castTo(x.dataType());
        SDVariable tanhX = sameDiff.math.tanh(x);
        SDVariable mask = gtMask.mul(tanhX.mul(tanhX).rsub(1.0));

        SDVariable ret = dZ.mul(tanhX).mul(mask).mul(-2.0);
        return Collections.singletonList(ret);
    }
}
