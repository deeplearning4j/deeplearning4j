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

package org.nd4j.linalg.api.ops.impl.transforms.bool;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformBoolOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;

import java.util.Collections;
import java.util.List;

public class MatchConditionTransform extends BaseTransformBoolOp {

    private Condition condition;
    private double compare;
    private double eps;
    private Conditions.ConditionMode mode;

    public MatchConditionTransform(SameDiff sameDiff, SDVariable in, Condition condition) {
        super(sameDiff, in, false);
        this.condition = condition;
        this.compare = condition.getValue();
        this.mode = condition.conditionType();
        this.eps = Nd4j.EPS_THRESHOLD;
        this.extraArgs = new Object[] {compare, eps,  mode.index};
    }

    public MatchConditionTransform() {}

    public MatchConditionTransform(@NonNull INDArray x, @NonNull INDArray y, @NonNull INDArray z, @NonNull Condition condition) {
        this(x, z, Nd4j.EPS_THRESHOLD, condition);
        // Pairwise MatchCondition compares against y, so it reads only {eps, mode};
        // the unary layout {compare, eps, mode} would shift eps into the mode slot.
        // setY() performs that ABI refresh and invalidates the cached extraArgz (never
        // closes it -- constant buffers may be shared) rather than duplicating the logic here.
        setY(y);
    }

    public MatchConditionTransform(@NonNull INDArray x, @NonNull INDArray z, @NonNull Condition condition) {
        this(x, z, Nd4j.EPS_THRESHOLD, condition);
    }

    public MatchConditionTransform(INDArray x, @NonNull Condition condition) {
        this(x, null, Nd4j.EPS_THRESHOLD, condition);
    }

    public MatchConditionTransform(INDArray x, INDArray z, double eps, @NonNull Condition condition) {
        super(x, null, z);

        this.compare = condition.getValue();
        this.mode = condition.conditionType();
        this.eps = eps;

        this.extraArgs = new Object[] {compare, eps, mode.index};
    }

    public MatchConditionTransform(INDArray x, double eps, @NonNull Condition condition) {
        this(x, null, eps, condition);
    }

    /**
     * Compares x against {@code compare} using the condition's mode. Most conditions ignore
     * {@link Condition#setValue}, so an explicit comparand has to travel with the op.
     */
    public static MatchConditionTransform against(@NonNull INDArray x, double compare, @NonNull Condition condition) {
        MatchConditionTransform op = new MatchConditionTransform(x, null, Nd4j.EPS_THRESHOLD, condition);
        op.compare = compare;
        op.extraArgs = new Object[] {compare, op.eps, op.mode.index};
        return op;
    }

    @Override
    public void setY(INDArray y) {
        super.setY(y);
        // The native unary ABI is [compare, eps, mode]; the pairwise ABI is [eps, mode].
        // Constant buffers are shared: invalidate this reference, never close the cached buffer.
        this.extraArgs = y == null ? new Object[] {compare, eps, mode.index}
                : new Object[] {eps, mode.index};
        this.extraArgz = null;
    }

    @Override
    public int opNum() {
        return 5;
    }

    @Override
    public boolean extraArgsAreConditionParams() {
        return true;
    }

    @Override
    public String opName() {
        return "match_condition_transform";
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
    public Type getOpType() {
        if(y == null)
            return Type.TRANSFORM_BOOL;
        return Type.PAIRWISE_BOOL;
    }

    @Override
    public Type opType() {
        if(y == null)
            return Type.TRANSFORM_BOOL;
        return Type.PAIRWISE_BOOL;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Collections.singletonList(sameDiff.zerosLike(arg()));
    }
}
