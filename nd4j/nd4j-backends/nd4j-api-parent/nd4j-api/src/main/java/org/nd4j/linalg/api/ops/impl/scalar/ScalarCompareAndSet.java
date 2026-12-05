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
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Legacy SCALAR op 33 (CompareAndSet, libnd4j/include/loops/legacy_ops.h): z[i] = condition(s) ? s : x[i].
 * The condition table is native's (ops.h conditionHolds): extra args are {compare, set, eps, mode}, with set unused
 * by the scalar kernel. Without a {@link Condition} the arguments are all 0 (mode 0, |s - 0| &lt;= 0), the scalar
 * kernel's own defaults.
 */
public class ScalarCompareAndSet extends BaseScalarOp {

    private double compare;
    private double eps;
    private int mode;

    public ScalarCompareAndSet() {}

    public ScalarCompareAndSet(SameDiff sd, SDVariable in, Number scalar) {
        super(sd, in, scalar, false, new Object[] {0.0, 0.0, 0.0, 0.0});
    }

    public ScalarCompareAndSet(SameDiff sd, SDVariable in, Number scalar, Condition condition) {
        super(sd, in, scalar, false, conditionArgs(condition));
        this.compare = condition.getValue();
        this.eps = condition.epsThreshold();
        this.mode = condition.conditionType().index;
    }

    public ScalarCompareAndSet(INDArray x, INDArray z, Number scalar, Condition condition) {
        super(x, null, z, scalar);
        this.compare = condition.getValue();
        this.eps = condition.epsThreshold();
        this.mode = condition.conditionType().index;
        this.extraArgs = conditionArgs(condition);
    }

    private static Object[] conditionArgs(Condition condition) {
        return new Object[] {condition.getValue(), 0.0, condition.epsThreshold(),
                (double) condition.conditionType().index};
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        Map<String, Object> ret = new LinkedHashMap<>();
        ret.put("compare", compare);
        ret.put("eps", eps);
        ret.put("mode", mode);
        return ret;
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        if (properties.containsKey("compare")) this.compare = ((Number) properties.get("compare")).doubleValue();
        if (properties.containsKey("eps")) this.eps = ((Number) properties.get("eps")).doubleValue();
        if (properties.containsKey("mode")) this.mode = ((Number) properties.get("mode")).intValue();
        this.extraArgs = new Object[] {compare, 0.0, eps, (double) mode};
    }

    @Override
    public int opNum() {
        return 33;
    }

    @Override
    public boolean extraArgsAreConditionParams() {
        return true;
    }

    @Override
    public String opName() {
        return "cas_scalar";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " + opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " + opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v1) {
        // The scalar either replaces every element (gradient 0) or none (gradient passes through).
        boolean replaced = Conditions.fromInt(mode, compare).apply(scalarValue.getDouble(0));
        return Collections.singletonList(replaced ? sameDiff.zerosLike(arg()) : i_v1.get(0));
    }
}
