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

package org.nd4j.linalg.api.ops.impl.transforms.comparison;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformSameOp;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;

import java.util.*;

public class CompareAndSet extends BaseTransformSameOp {

    private Condition condition;
    private double compare;
    private double set;
    private double eps;
    private Conditions.ConditionMode mode;

    public CompareAndSet(SameDiff sameDiff, SDVariable to, Number set, Condition condition) {
        super(sameDiff, to, false);
        this.condition = condition;
        this.compare = condition.getValue();
        this.set = set.doubleValue();
        this.mode = condition.conditionType();
        this.eps = condition.epsThreshold();
        this.extraArgs = new Object[] {compare, set, eps, (double) mode.index};
    }

    /**
     * The graph form of {@link #CompareAndSet(INDArray, INDArray, INDArray, Condition)}: z[i] = condition(y[i]) ? y[i] : x[i],
     * the PAIRWISE CompareAndSet kernel (opNum 12, since y is present).
     */
    public CompareAndSet(SameDiff sameDiff, SDVariable x, SDVariable y, Condition condition) {
        super(sameDiff, x, y, false);
        this.condition = condition;
        this.compare = condition.getValue();
        this.set = 0;
        this.mode = condition.conditionType();
        this.eps = condition.epsThreshold();
        this.extraArgs = new Object[] {compare, set, eps, (double) mode.index};
    }

    public CompareAndSet() {
    }

    public CompareAndSet(INDArray x, double compare, double set, double eps) {
        this(x, compare, set, eps, null);
    }

    public CompareAndSet(INDArray x, double compare, double set, double eps, Condition condition) {
        super(x);
        this.compare = compare;
        this.set = set;
        this.eps = eps;
        if (condition == null)
            this.mode = Conditions.fromInt(0).conditionType();
        else
            this.mode = condition.conditionType();

        this.extraArgs = new Object[]{compare, set, eps, (double) mode.index};
    }


    /**
     * With this constructor, op will check each X element against given Condition, and if condition met, element will be replaced with Set value
     *
     *
     * Pseudocode:
     * z[i] = condition(x[i]) ? set : x[i];
     *
     * PLEASE NOTE: X will be modified inplace.
     *
     * @param x
     * @param set
     * @param condition
     */
    public CompareAndSet(INDArray x, double set, Condition condition) {
        this(x, x, set, condition);
    }


    /**
     * With this constructor, op will check each X element against given Condition, and if condition met, element will be replaced with Set value
     *
     * Pseudocode:
     * z[i] = condition(x[i]) ? set : x[i];
     *
     * @param x
     * @param set
     * @param condition
     */
    public CompareAndSet(INDArray x, INDArray z, double set, Condition condition) {
        super(x, null, z);
        this.compare = condition.getValue();
        this.set = set;
        this.eps = condition.epsThreshold();
        this.mode = condition.conditionType();
        this.extraArgs = new Object[]{compare, set, eps, (double) mode.index};
    }

    /**
     * With this constructor, op will check each Y element against given Condition, and if condition met, element Z will be set to Y value, and X otherwise
     *
     * PLEASE NOTE: X will be modified inplace.
     *
     * Pseudocode:
     * z[i] = condition(y[i]) ? y[i] : x[i];
     *
     * @param x
     * @param y
     * @param condition
     */
    public CompareAndSet(INDArray x, INDArray y, Condition condition) {
        this(x, y, x, condition);
    }


    /**
     * With this constructor, op will check each Y element against given Condition, and if condition met, element Z will be set to Y value, and X otherwise
     *
     * Pseudocode:
     * z[i] = condition(y[i]) ? y[i] : x[i];
     *
     * @param x
     * @param y
     * @param z
     * @param condition
     */
    public CompareAndSet(INDArray x, INDArray y, INDArray z, Condition condition) {
        super(x, y, z);
        this.compare = condition.getValue();
        this.set = 0;
        this.eps = condition.epsThreshold();
        this.mode = condition.conditionType();
        this.extraArgs = new Object[]{compare, set, eps, (double)mode.index};
    }

    /**
     * This constructor is shortcut to epsEquals.
     *
     * @param x
     * @param z
     * @param compare
     * @param set
     * @param eps
     */
    public CompareAndSet(INDArray x, INDArray z, double compare, double set, double eps) {
        super(x, z);
        this.compare = compare;
        this.set = set;
        this.eps = eps;
        this.mode = Conditions.fromInt(0,compare).conditionType();
        this.extraArgs = new Object[]{compare, set, eps, (double) mode.index};
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        Map<String,Object> ret = new LinkedHashMap<>();
        ret.put("compare",compare);
        ret.put("set",set);
        ret.put("eps",eps);
        ret.put("mode",mode);
        return ret;
    }


    /**
     * TRANSFORM_SAME 13 for the one-operand form, PAIRWISE 12 when a y operand exists. A graph-mode op
     * holds no arrays, so its own registered inputs decide: reading only {@code y()} numbered every
     * two-input SameDiff CompareAndSet 13, which is PAIRWISE CompareAndReplace's kernel
     * ({@code z = cond(x) ? y : x} instead of {@code z = cond(y) ? y : x}).
     */
    @Override
    public int opNum() {
        return hasYOperand() ? 12 : 13;
    }

    private boolean hasYOperand() {
        if (y() != null) return true;
        if (sameDiff == null || getOwnName() == null || !sameDiff.opExists(getOwnName())) return false;
        SDVariable[] args = args();
        return args != null && args.length >= 2;
    }

    @Override
    public boolean extraArgsAreConditionParams() {
        return true;
    }

    @Override
    public String opName() {
        return "cas";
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
    public void setPropertiesForFunction(Map<String, Object> properties) {
        if(properties.containsKey("compare")) {
            this.compare = ((Number) properties.get("compare")).doubleValue();
        }

        if(properties.containsKey("mode")) {
            this.mode = Conditions.ConditionMode.fromProperty(properties.get("mode"));
            // Without a comparison value the condition uses its default.
            this.condition = properties.containsKey("compare") ? Conditions.fromInt(mode.index, compare) : Conditions.fromInt(mode.index);
        }

        if(properties.containsKey("set")) {
            Double set = (Double) properties.get("set");
            this.set = set;
        }

        if(properties.containsKey("eps")) {
            Double eps = (Double) properties.get("eps");
            this.eps = eps;
        }
    }


    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradient) {
        SDVariable[] args = args();
        if (args.length >= 2) {
            //Pairwise form z = cond(y) ? y : x: the matched elements come from y, the rest from x
            SDVariable maskMatched = sameDiff.matchCondition(args[1], condition).castTo(args[1].dataType());
            SDVariable gradX = gradient.get(0).mul(maskMatched.rsub(1.0).castTo(args[0].dataType()));
            SDVariable gradY = gradient.get(0).mul(maskMatched);
            return Arrays.asList(gradX, gradY);
        }
        //Pass through gradient where condition is NOT matched (condition matched: output replaced by scalar)
        SDVariable maskNotMatched = sameDiff.matchCondition(arg(), condition).castTo(arg().dataType()).rsub(1.0);
        return Collections.singletonList(gradient.get(0).mul(maskNotMatched));
    }
}

