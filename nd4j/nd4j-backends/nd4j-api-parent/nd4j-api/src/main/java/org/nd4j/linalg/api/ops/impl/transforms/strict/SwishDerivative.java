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
 * Swish derivative
 *
 * @author Adam Gibson
 */
public class SwishDerivative extends BaseTransformStrictOp {

    public SwishDerivative(SameDiff sameDiff, SDVariable i_v) {
        super(sameDiff, i_v, false);
    }

    public SwishDerivative() {}

    public SwishDerivative(INDArray x, INDArray z) {
        super(x, z);
    }

    public SwishDerivative(INDArray x) {
        super(x);
    }

    @Override
    public int opNum() {
        return 13;
    }

    @Override
    public String opName() {
        return "_swishderivative";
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
     * f(x) = s*(1+x*(1-s)), s=sigmoid(x). d/dx[s*(1+x*(1-s))] = s*(1-s)*(2+x*(1-2*s)).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable dZ = f1.get(0);
        SDVariable s = sameDiff.nn.sigmoid(x);
        SDVariable sigDeriv = s.mul(s.rsub(1.0));
        SDVariable oneMinus2s = s.mul(-2.0).add(1.0);
        SDVariable inner = x.mul(oneMinus2s).add(2.0);
        SDVariable ret = dZ.mul(sigDeriv).mul(inner);
        return Collections.singletonList(ret);
    }
}
