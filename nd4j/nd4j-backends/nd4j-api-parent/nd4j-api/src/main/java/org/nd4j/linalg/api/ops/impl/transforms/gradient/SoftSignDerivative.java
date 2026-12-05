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

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformStrictOp;

import java.util.Collections;
import java.util.List;

@Deprecated
@NoArgsConstructor
public class SoftSignDerivative extends BaseTransformStrictOp {
    public SoftSignDerivative(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
    }

    public SoftSignDerivative(SameDiff sameDiff, SDVariable i_v) {
        this(sameDiff, i_v, false);
    }

    public SoftSignDerivative(INDArray x, INDArray z) {
        super(x, z);
    }

    public SoftSignDerivative(INDArray x) {
        super(x);
    }

    @Override
    public int opNum() {
        return 7;
    }

    @Override
    public String opName() {
        return "softsignderivative";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " + opName());
    }

    /**
     * softsignderivative computes f(x) = 1/(1+|x|)^2 directly (unary - this op is itself the
     * derivative of softsign, native: templatemath.h sd_softsignderivative). Writing u = 1+|x|:
     * f'(x) = -2*sign(x)/u^3 (the kink in |x| at x=0 is treated as locally constant via native's
     * own sign(0)=0 convention). The previous implementation returned a constant 0, ignoring that
     * this function is smooth and non-trivial everywhere.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v) {
        SDVariable x = arg();
        SDVariable dZ = i_v.get(0);

        SDVariable u = sameDiff.math.abs(x).add(1.0);
        SDVariable u3 = u.mul(u).mul(u);
        SDVariable signX = sameDiff.math.sign(x);

        SDVariable ret = dZ.mul(signX).mul(u3.rdiv(1.0)).mul(-2.0);
        return Collections.singletonList(ret);
    }

}
