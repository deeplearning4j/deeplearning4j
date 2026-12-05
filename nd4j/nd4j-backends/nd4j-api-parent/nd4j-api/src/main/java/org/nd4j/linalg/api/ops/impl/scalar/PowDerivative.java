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

package org.nd4j.linalg.api.ops.impl.scalar;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseScalarOp;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class PowDerivative extends BaseScalarOp {
    private double pow;

    public PowDerivative(SameDiff sameDiff, SDVariable i_v, boolean inPlace, double pow) {
        super(sameDiff, i_v, pow, inPlace);
        this.pow = pow;
        this.extraArgs = new Object[] {pow};
    }

    public PowDerivative(SameDiff sameDiff, SDVariable i_v, double pow) {
        this(sameDiff, i_v, false, pow);
    }

    /** The scalar-op constructor shape every sibling {@code BaseScalarOp} exposes: {@code (SameDiff, SDVariable, Number)}. */
    public PowDerivative(SameDiff sameDiff, SDVariable i_v, Number pow) {
        this(sameDiff, i_v, false, pow.doubleValue());
    }

    public PowDerivative() {}

    public PowDerivative(INDArray x, INDArray z, double pow) {
        super(x, z, pow);
        this.pow = pow;
    }

    public PowDerivative(INDArray x, double pow) {
        super(x, pow);
        this.pow = pow;
    }

    @Override
    public int opNum() {
        return 32;
    }

    @Override
    public String opName() {
        return "_powderivative";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        Map<String, Object> ret = new LinkedHashMap<>();
        ret.put("pow", pow);
        return ret;
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        Object value = properties.get("pow");
        if (value instanceof Number) {
            this.pow = ((Number) value).doubleValue();
            this.extraArgs = new Object[]{this.pow};
        }
    }

    /**
     * _powderivative (native ops.h DECLARE_BINARY_MATH_OP_WITH_STARTING(PowDerivative, ...), params[0]
     * branch): y = pow * x^(pow-1), the derivative of x^pow w.r.t. x for the fixed scalar exponent
     * `pow` baked into this op's extraArgs (not a tensor input - BaseScalarOp has a single SDVariable
     * input). This op's own derivative is d/dx[pow * x^(pow-1)] = pow*(pow-1) * x^(pow-2).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable x = arg(0);
        SDVariable ret = f1.get(0).mul(pow * (pow - 1.0)).mul(sameDiff.math().pow(x, pow - 2.0));
        return Collections.singletonList(ret);
    }
}
