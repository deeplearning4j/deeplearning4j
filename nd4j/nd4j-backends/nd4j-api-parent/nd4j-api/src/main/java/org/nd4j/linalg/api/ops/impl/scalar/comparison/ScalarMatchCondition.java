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

package org.nd4j.linalg.api.ops.impl.scalar.comparison;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseScalarBoolOp;

import java.util.Arrays;
import java.util.List;

/**
 * Scalar form of the native SCALAR_BOOL MatchCondition op (opNum 5): with no extraArgs it
 * degenerates to {@code d1 == scalar} (mode 0, eps 0); with extraArgs supplied, {@code compare =
 * extraArgs[0]}, {@code eps = extraArgs[1]}, {@code mode = extraArgs[2]} select one of the native
 * {@code op_logic} comparison modes. Distinct from the unrelated REDUCE_LONG MatchCondition.
 */
public class ScalarMatchCondition extends BaseScalarBoolOp {
    public ScalarMatchCondition() {
    }

    public ScalarMatchCondition(INDArray x, Number num) {
        super(x, num);
    }

    public ScalarMatchCondition(INDArray x) {
        this(x, 0);
    }

    public ScalarMatchCondition(INDArray x, INDArray z, Number num) {
        super(x, null, z, num);
    }

    public ScalarMatchCondition(SameDiff sameDiff, SDVariable i_v, Number scalar) {
        super(sameDiff, i_v, scalar);
    }

    public ScalarMatchCondition(SameDiff sameDiff, SDVariable i_v, Number scalar, boolean inPlace) {
        super(sameDiff, i_v, scalar, inPlace);
    }

    public ScalarMatchCondition(SameDiff sameDiff, SDVariable i_v, Number scalar, boolean inPlace, Object[] extraArgs) {
        super(sameDiff, i_v, scalar, inPlace, extraArgs);
    }

    public ScalarMatchCondition(SameDiff sameDiff, SDVariable i_v, Number scalar, Object[] extraArgs) {
        super(sameDiff, i_v, scalar, extraArgs);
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
        return "match_condition_scalar";
    }

    @Override
    public long[] getDimension() {
        return null;
    }

    @Override
    public void setDimension(long... dimension) {

    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Arrays.asList(sameDiff.zerosLike(arg()));
    }

    @Override
    public String onnxName() {
        return "ScalarMatchCondition";
    }
}
