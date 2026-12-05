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

package org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformBoolOp;

import java.util.Arrays;
import java.util.List;

/**
 * 2-operand PAIRWISE_BOOL MatchCondition (opNum 5): the compare value is {@code d2} (the y
 * operand); with no extraArgs it degenerates to {@code d1 == d2} (mode 0, eps 0); with extraArgs
 * supplied, {@code eps = extraArgs[0]} and {@code mode = extraArgs[1]} select one of the native
 * {@code op_logic} comparison modes (the native pairwise ABI and the KernelSpec row's T params). Named {@code PairwiseMatchCondition} rather than
 * {@code MatchCondition} to avoid colliding with the unrelated REDUCE_LONG
 * {@code org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition} already imported by
 * {@code LegacyOpMapper}.
 */
public class PairwiseMatchCondition extends BaseTransformBoolOp {

    protected double compare = 0.0;
    protected double eps = 0.0;
    protected double mode = 0.0;

    public PairwiseMatchCondition(SameDiff sameDiff, SDVariable ix, SDVariable iy) {
        super(sameDiff, ix, iy);
    }

    public PairwiseMatchCondition(SameDiff sameDiff, SDVariable i_v, boolean inPlace) {
        super(sameDiff, i_v, inPlace);
        this.extraArgs = new Object[] {this.eps, this.mode};
    }

    public PairwiseMatchCondition(SameDiff sameDiff, SDVariable i_v, boolean inPlace, double compare, double eps, double mode) {
        super(sameDiff, i_v, inPlace);
        this.compare = compare;
        this.eps = eps;
        this.mode = mode;
        this.extraArgs = new Object[] {this.eps, this.mode};
    }

    public PairwiseMatchCondition() {}

    public PairwiseMatchCondition(@NonNull INDArray x, @NonNull INDArray y) {
        this(x, y, x, 0.0, 0.0, 0.0);
    }

    public PairwiseMatchCondition(@NonNull INDArray x, @NonNull INDArray y, INDArray z) {
        this(x, y, z, 0.0, 0.0, 0.0);
    }

    public PairwiseMatchCondition(@NonNull INDArray x, @NonNull INDArray y, INDArray z, double compare, double eps, double mode) {
        super(x, y, z);
        this.compare = compare;
        this.eps = eps;
        this.mode = mode;
        this.extraArgs = new Object[] {this.eps, this.mode};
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
    public Type getOpType() {
        return Type.PAIRWISE_BOOL;
    }

    @Override
    public Type opType() {
        return Type.PAIRWISE_BOOL;
    }

    @Override
    public String opName() {
        return "match_condition_pairwise";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No Tensorflow op opName found for " +  opName());
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        return Arrays.asList(sameDiff.zerosLike(larg()), sameDiff.zerosLike(rarg()));
    }
}
