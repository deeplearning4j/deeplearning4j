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

package org.nd4j.linalg.api.ops.impl.reduce.longer;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseReduceLongOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;

import java.util.Collections;
import java.util.List;

public class MatchCondition extends BaseReduceLongOp {

    /**
     * Condition mode of every constructor that supplies a comparand ({@code compare}) but no explicit
     * mode: {@link Conditions.ConditionMode#EPSILON_EQUALS}, i.e. {@code |x - compare| <= eps}. This is the
     * native default for a comparison without a mode (libnd4j/include/ops/ops.h {@code
     * MatchCondition::op(d1, d2)}: "compare d1 to d2 with eps=0 and mode=0 (equals)"). The kernel reads
     * {@code {compare, eps, mode}} from {@code extraParams} and returns 0 for a null {@code extraParams}
     * (ops.h {@code MatchCondition::op(d1, extraParams)}: {@code if (extraParams == nullptr) return 0}),
     * so a constructor that left {@code extraArgs} unset matched nothing.
     */
    private static final int DEFAULT_MODE = Conditions.ConditionMode.EPSILON_EQUALS.index;

    private double compare;
    private double eps;
    private Conditions.ConditionMode mode;

    public MatchCondition(SameDiff sameDiff, SDVariable in, Condition condition) {
        this(sameDiff, in, condition, false, null);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable in, Condition condition, boolean keepDims, long... dimensions) {
        super(sameDiff, in, dimensions, keepDims);
        this.compare = condition.getValue();
        this.mode = condition.conditionType();
        this.eps = Nd4j.EPS_THRESHOLD;
        this.extraArgs = new Object[] {compare, eps, (double) mode.index};
    }

    public MatchCondition() {}

    public MatchCondition(INDArray x, Condition condition, long... dimensions) {
        this(x, Nd4j.EPS_THRESHOLD, condition, dimensions);
    }

    public MatchCondition(INDArray x, Condition condition, boolean keepDims, long... dimensions) {
        this(x, Nd4j.EPS_THRESHOLD, condition, dimensions);
        this.keepDims = keepDims;
    }

    public MatchCondition(INDArray x, double eps, Condition condition, long... dimensions) {
        super(x);
        this.compare = condition.getValue();
        this.mode = condition.conditionType();
        this.eps = eps;

        this.extraArgs = new Object[] {compare, eps, mode.index};

        defineDimensions(dimensions);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, long[] dimensions, double compare) {
        super(sameDiff, i_v, i_v2, dimensions);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, boolean keepDims, double compare) {
        super(sameDiff, i_v, keepDims);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable dimensions, boolean keepDims, double compare) {
        super(sameDiff, i_v, dimensions, keepDims);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, double compare) {
        super(sameDiff, i_v, i_v2);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable input, long[] dimensions, boolean keepDims, double compare) {
        super(sameDiff, input, dimensions, keepDims);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, long[] dimensions, boolean keepDims, double compare) {
        super(sameDiff, i_v, i_v2, dimensions, keepDims);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, double compare) {
        super(sameDiff, i_v);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable input, double compare, long... dimensions) {
        super(sameDiff, input, dimensions);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, double compare, long... dimensions) {
        super(x, dimensions);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, boolean keepDims, double compare, long... dimensions) {
        super(x, keepDims, dimensions);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, INDArray z, double compare, long... dimensions) {
        super(x, z, dimensions);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, INDArray y, INDArray z, double compare, long... dimensions) {
        super(x, y, z, dimensions);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, double compare) {
        super(sameDiff);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, SDVariable dimensions, double compare) {
        super(sameDiff, i_v, i_v2, dimensions);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(double compare) {
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, INDArray y, INDArray z, boolean keepDims, long[] dimensions, double compare) {
        super(x, y, z, keepDims, dimensions);
        setCondition(compare, Nd4j.EPS_THRESHOLD, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, long[] dimensions, double compare, double eps) {
        super(sameDiff, i_v, i_v2, dimensions);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, boolean keepDims, double compare, double eps) {
        super(sameDiff, i_v, keepDims);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable dimensions, boolean keepDims, double compare, double eps) {
        super(sameDiff, i_v, dimensions, keepDims);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, double compare, double eps) {
        super(sameDiff, i_v, i_v2);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable input, long[] dimensions, boolean keepDims, double compare, double eps) {
        super(sameDiff, input, dimensions, keepDims);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, long[] dimensions, boolean keepDims, double compare, double eps) {
        super(sameDiff, i_v, i_v2, dimensions, keepDims);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, double compare, double eps) {
        super(sameDiff, i_v);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable input, double compare, double eps, long... dimensions) {
        super(sameDiff, input, dimensions);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, double compare, double eps, long... dimensions) {
        super(x, dimensions);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, boolean keepDims, double compare, double eps, long... dimensions) {
        super(x, keepDims, dimensions);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, INDArray z, double compare, double eps, long... dimensions) {
        super(x, z, dimensions);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, INDArray y, INDArray z, double compare, double eps, long... dimensions) {
        super(x, y, z, dimensions);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, double compare, double eps) {
        super(sameDiff);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, SDVariable dimensions, double compare, double eps) {
        super(sameDiff, i_v, i_v2, dimensions);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(double compare, double eps) {
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(INDArray x, INDArray y, INDArray z, boolean keepDims, long[] dimensions, double compare, double eps) {
        super(x, y, z, keepDims, dimensions);
        setCondition(compare, eps, DEFAULT_MODE);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, long[] dimensions, double compare, double eps, int mode) {
        super(sameDiff, i_v, i_v2, dimensions);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, boolean keepDims, double compare, double eps, int mode) {
        super(sameDiff, i_v, keepDims);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable dimensions, boolean keepDims, double compare, double eps, int mode) {
        super(sameDiff, i_v, dimensions, keepDims);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, double compare, double eps, int mode) {
        super(sameDiff, i_v, i_v2);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable input, long[] dimensions, boolean keepDims, double compare, double eps, int mode) {
        super(sameDiff, input, dimensions, keepDims);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, long[] dimensions, boolean keepDims, double compare, double eps, int mode) {
        super(sameDiff, i_v, i_v2, dimensions, keepDims);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, double compare, double eps, int mode) {
        super(sameDiff, i_v);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable input, double compare, double eps, int mode, long... dimensions) {
        super(sameDiff, input, dimensions);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(INDArray x, double compare, double eps, int mode, long... dimensions) {
        super(x, dimensions);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(INDArray x, boolean keepDims, double compare, double eps, int mode, long... dimensions) {
        super(x, keepDims, dimensions);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(INDArray x, INDArray z, double compare, double eps, int mode, long... dimensions) {
        super(x, z, dimensions);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(INDArray x, INDArray y, INDArray z, double compare, double eps, int mode, long... dimensions) {
        super(x, y, z, dimensions);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(SameDiff sameDiff, double compare, double eps, int mode) {
        super(sameDiff);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, SDVariable dimensions, double compare, double eps, int mode) {
        super(sameDiff, i_v, i_v2, dimensions);
        setCondition(compare, eps, mode);
    }

    public MatchCondition(double compare, double eps, int mode) {
        setCondition(compare, eps, mode);
    }

    public MatchCondition(INDArray x, INDArray y, INDArray z, boolean keepDims, long[] dimensions, double compare, double eps, int mode) {
        super(x, y, z, keepDims, dimensions);
        setCondition(compare, eps, mode);
    }

    /** The kernel reads {compare, eps, mode} from the extra arguments; without them it matches nothing. */
    private void setCondition(double compare, double eps, int mode) {
        this.compare = compare;
        this.eps = eps;
        this.mode = Conditions.ConditionMode.fromNumber(mode);
        this.extraArgs = new Object[] {compare, eps, (double) mode};
    }

    @Override
    public int opNum() {
        return 2;
    }

    @Override
    public boolean extraArgsAreConditionParams() {
        return true;
    }

    @Override
    public String opName() {
        return "match_condition";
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
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Collections.singletonList(sameDiff.zerosLike(arg()));
    }
}
